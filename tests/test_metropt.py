"""Unit tests for MetroPT-3/2 ingestion, OT feature extraction, chaos injection, and labeling."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fieldgraph.metropt import (
    CHAOS_MODES,
    METROPT2_FAILURES,
    METROPT3_FAILURES,
    RAW_PLC_TAG_MAP,
    FailureInterval,
    extract_feature_windows,
    extract_window_from_arrays,
    ingest_metropt2_to_parquet,
    ingest_metropt3_to_parquet,
    inject_ot_chaos,
    label_windows_for_failures,
)
from fieldgraph.types import TelemetryFeatureWindow, parse_iso


def _make_healthy_arrays(
    n: int = 180,
    start_dt: datetime | None = None,
    step_sec: float = 10.0,
    oil_slope_per_hr: float = 0.0,
    seed: int = 7,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Generate realistic healthy 10s APU telemetry arrays."""
    rng = np.random.default_rng(seed)
    t0 = (start_dt or datetime(2020, 4, 10, 8, 0, 0, tzinfo=timezone.utc)).timestamp()
    ts = t0 + np.arange(n, dtype=np.float64) * step_sec
    hours = (ts - ts[0]) / 3600.0

    # Periodic compressor cycle (~15% duty)
    active = (np.arange(n) % 20) < 3
    cols: dict[str, np.ndarray] = {
        "TP2": np.where(active, 7.5 + rng.normal(0, 0.15, n), -0.01 + rng.normal(0, 0.005, n)),
        "TP3": 9.2 + rng.normal(0, 0.08, n),
        "H1": np.where(active, -0.01, 9.1) + rng.normal(0, 0.02, n),
        "DV_pressure": -0.02 + rng.normal(0, 0.004, n),
        "Reservoirs": 9.2 + rng.normal(0, 0.08, n),
        "Oil_temperature": 58.0 + oil_slope_per_hr * hours + rng.normal(0, 0.05, n),
        "Motor_current": np.where(active, 5.2 + rng.normal(0, 0.1, n), 0.04 + rng.normal(0, 0.002, n)),
        "COMP": np.where(active, 0.0, 1.0),
        "DV_electric": np.where(active, 1.0, 0.0),
        "Towers": np.ones(n, dtype=np.float64),
        "MPG": np.where(active, 0.0, 1.0),
        "LPS": np.zeros(n, dtype=np.float64),
        "Pressure_switch": np.ones(n, dtype=np.float64),
        "Oil_level": np.ones(n, dtype=np.float64),
        "Caudal_impulses": np.ones(n, dtype=np.float64),
    }
    return ts, cols


def _write_metropt_csv(
    path: Path,
    ts: np.ndarray,
    cols: dict[str, np.ndarray],
    *,
    leading_index: bool = True,
    dv_typo: bool = True,
    extra_metropt2_cols: bool = False,
    append_corrupt_tail: bool = False,
) -> None:
    dv_name = "DV_eletric" if dv_typo else "DV_electric"
    ordered_cols = [
        ("TP2", "TP2"),
        ("TP3", "TP3"),
        ("H1", "H1"),
        ("DV_pressure", "DV_pressure"),
        ("Reservoirs", "Reservoirs"),
        ("Oil_temperature", "Oil_temperature"),
        ("Motor_current", "Motor_current"),
        ("COMP", "COMP"),
        (dv_name, "DV_electric"),
        ("Towers", "Towers"),
        ("MPG", "MPG"),
        ("LPS", "LPS"),
        ("Pressure_switch", "Pressure_switch"),
        ("Oil_level", "Oil_level"),
        ("Caudal_impulses", "Caudal_impulses"),
    ]
    header = ([""] if leading_index else []) + ["timestamp"] + [h for h, _ in ordered_cols]
    if extra_metropt2_cols:
        header += ["Flowmeter", "gpsLat", "gpsLong", "gpsSpeed", "gpsQuality"]

    lines = [",".join(header)]
    for i in range(len(ts)):
        dt = datetime.fromtimestamp(float(ts[i]), tz=timezone.utc)
        ts_str = (
            dt.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            if extra_metropt2_cols
            else dt.strftime("%Y-%m-%d %H:%M:%S")
        )
        row = ([str(i * 10)] if leading_index else []) + [ts_str]
        for _, src_key in ordered_cols:
            row.append(f"{float(cols[src_key][i]):.6f}")
        if extra_metropt2_cols:
            row += ["0.25", "41.140176", "-8.609454", "22.0", "1.0"]
        lines.append(",".join(row))

    if append_corrupt_tail:
        lines.append("2022-07-23 19:24:27.961,-0.01,9.6,9.58")  # truncated OT log tail

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Metadata & Ground-Truth Intervals
# ---------------------------------------------------------------------------


def test_documented_failure_intervals_and_plc_map() -> None:
    assert len(METROPT3_FAILURES) == 4
    assert [f.episode_id for f in METROPT3_FAILURES] == ["m3_ep1", "m3_ep2", "m3_ep3", "m3_ep4"]
    assert all(f.dataset == "metropt3" and f.failure_mode == "AIR_LEAK" for f in METROPT3_FAILURES)
    assert METROPT3_FAILURES[0].start_time == "2020-04-18T00:00:00+00:00"
    assert METROPT3_FAILURES[3].end_time == "2020-07-15T19:00:00+00:00"

    assert len(METROPT2_FAILURES) == 2
    assert METROPT2_FAILURES[0].episode_id == "m2_ep1"
    assert METROPT2_FAILURES[0].failure_mode == "AIR_LEAK"
    assert METROPT2_FAILURES[0].lps_trigger_time == "2022-06-04T11:26:01+00:00"
    assert METROPT2_FAILURES[1].episode_id == "m2_ep2"
    assert METROPT2_FAILURES[1].failure_mode == "OIL_LEAK"
    assert METROPT2_FAILURES[1].lps_trigger_time == "2022-07-13T19:43:52+00:00"

    for f in METROPT3_FAILURES + METROPT2_FAILURES:
        assert isinstance(f, FailureInterval)
        assert parse_iso(f.start_time) < parse_iso(f.end_time)

    expected_tags = {
        "APU01_PT_TP2": ("TP2", "bar"),
        "APU01_PT_TP3": ("TP3", "bar"),
        "APU01_TT_OIL": ("Oil_temperature", "degC"),
        "APU01_IT_MOTOR": ("Motor_current", "A"),
        "APU01_DI_LPS": ("LPS", "bool"),
        "APU01_DI_OIL_LVL": ("Oil_level", "bool"),
        "APU01_PT_DV": ("DV_pressure", "bar"),
    }
    assert set(RAW_PLC_TAG_MAP.keys()) == set(expected_tags.keys())
    for tag, (col, unit) in expected_tags.items():
        meta = RAW_PLC_TAG_MAP[tag]
        assert meta["column"] == col
        assert meta["unit"] == unit
        assert meta["sensor_id"].startswith("sensor_")
        lo, hi = meta["bounds"]
        assert lo < hi


# ---------------------------------------------------------------------------
# Ingestion: MetroPT-3 & MetroPT-2 -> Zstd Parquet
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("leading_index", "dv_typo"),
    [(True, True), (False, False), (True, False), (False, True)],
)
def test_ingest_metropt3_to_parquet_variants(
    tmp_path: Path,
    leading_index: bool,
    dv_typo: bool,
) -> None:
    ts, cols = _make_healthy_arrays(n=36, step_sec=10.0)
    csv_path = tmp_path / "metropt3.csv"
    out_parquet = tmp_path / "out" / "metropt3.parquet"
    _write_metropt_csv(
        csv_path,
        ts,
        cols,
        leading_index=leading_index,
        dv_typo=dv_typo,
    )

    summary = ingest_metropt3_to_parquet(csv_path, out_parquet)
    assert out_parquet.exists()
    assert summary["rows"] == 36
    assert summary["start_time"] == "2020-04-10T08:00:00+00:00"
    assert summary["end_time"] == "2020-04-10T08:05:50+00:00"
    assert summary["size_bytes"] > 0
    assert summary["elapsed_ms"] >= 0.0

    con = duckdb.connect()
    try:
        desc = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{out_parquet}')").fetchall()
        col_types = {row[0]: row[1] for row in desc}
        assert col_types["timestamp"] == "TIMESTAMP"
        assert "DV_electric" in col_types
        assert "DV_eletric" not in col_types
        assert "column0" not in col_types
    finally:
        con.close()


def test_ingest_metropt2_downsampling_and_corrupt_tail(tmp_path: Path) -> None:
    # 120 seconds at 1 Hz -> 12 aligned 10-second buckets
    start_dt = datetime(2022, 6, 4, 10, 20, 0, tzinfo=timezone.utc)
    ts, cols = _make_healthy_arrays(n=120, start_dt=start_dt, step_sec=1.0)
    # Inject a brief 1-second LPS spike inside the 3rd bucket (t = 25s)
    cols["LPS"][25] = 1.0
    # Make bucket 0 have a known exact TP3 mean
    cols["TP3"][:10] = np.linspace(8.0, 9.8, 10)

    csv_path = tmp_path / "metropt2.csv"
    out_parquet = tmp_path / "metropt2_10s.parquet"
    _write_metropt_csv(
        csv_path,
        ts,
        cols,
        leading_index=False,
        dv_typo=True,
        extra_metropt2_cols=True,
        append_corrupt_tail=True,
    )

    summary = ingest_metropt2_to_parquet(csv_path, out_parquet, downsample_sec=10)
    assert summary["rows"] == 12
    assert summary["start_time"] == "2022-06-04T10:20:00+00:00"
    assert summary["end_time"] == "2022-06-04T10:21:50+00:00"
    assert summary["size_bytes"] > 0

    tbl = pq.read_table(out_parquet)
    assert tbl.num_rows == 12
    assert "DV_electric" in tbl.column_names
    assert "gpsLat" not in tbl.column_names
    tp3_vals = tbl["TP3"].to_numpy()
    lps_vals = tbl["LPS"].to_numpy()
    assert pytest.approx(float(tp3_vals[0]), abs=1e-4) == 8.9
    # Brief 1s LPS spike preserved via MAX aggregation
    assert float(lps_vals[2]) == 1.0
    assert float(lps_vals[0]) == 0.0

    with pytest.raises(ValueError, match="downsample_sec"):
        ingest_metropt2_to_parquet(csv_path, out_parquet, downsample_sec=0)


# ---------------------------------------------------------------------------
# Feature Window Extraction & Dirty-OT Deterministic Health Flags
# ---------------------------------------------------------------------------


def test_extract_window_from_arrays_healthy_and_slope() -> None:
    ts, cols = _make_healthy_arrays(n=180, oil_slope_per_hr=6.0)
    # Remove noise from oil temp to test exact OLS slope recovery
    hours = (ts - ts[0]) / 3600.0
    cols["Oil_temperature"] = 55.0 + 6.0 * hours

    win = extract_window_from_arrays(ts, cols, dataset="metropt3", asset_id="apu_01")
    assert isinstance(win, TelemetryFeatureWindow)
    assert win.asset_id == "apu_01"
    assert win.dataset == "metropt3"
    assert win.sample_count == 180
    assert pytest.approx(win.oil_temp_slope_per_hr, abs=1e-6) == 6.0
    assert pytest.approx(win.comp_duty_ratio, abs=1e-6) == 0.15
    assert pytest.approx(win.dv_electric_duty_ratio, abs=1e-6) == 0.15
    assert win.lps_active_ratio == 0.0
    assert win.oil_level_low_ratio == 0.0
    assert win.pressure_switch_ratio == 1.0
    assert win.stuck_sensors == []
    assert win.packet_gap_ratio == 0.0
    assert win.startup_transient is False
    assert win.in_planned_outage is False
    assert win.sensor_health_ok is True
    assert win.anomaly_score < 0.5


def test_extract_window_accepts_dv_eletric_alias() -> None:
    ts, cols = _make_healthy_arrays(n=60)
    cols["DV_eletric"] = cols.pop("DV_electric")
    win = extract_window_from_arrays(ts, cols)
    assert pytest.approx(win.dv_electric_duty_ratio, abs=1e-6) == 0.15


def test_extract_window_high_anomaly_and_planned_outage_muting() -> None:
    start_dt = datetime(2020, 4, 18, 12, 0, 0, tzinfo=timezone.utc)
    ts, cols = _make_healthy_arrays(n=180, start_dt=start_dt)
    # Simulate active severe air leak
    cols["DV_pressure"] = 1.9 + np.linspace(0.0, 0.1, 180)
    cols["TP3"] = 6.8 + np.linspace(0.0, -0.3, 180)
    cols["Oil_temperature"] = 78.0 + np.linspace(0.0, 2.0, 180)
    cols["COMP"] = np.zeros(180)
    cols["DV_electric"] = np.ones(180)
    cols["LPS"] = np.ones(180) * 0.5

    win_live = extract_window_from_arrays(ts, cols)
    assert win_live.sensor_health_ok is True
    assert win_live.in_planned_outage is False
    assert 6.0 <= win_live.anomaly_score <= 10.0

    # Overlapping planned outage mutes anomaly_score
    outages = [("2020-04-18T11:30:00+00:00", "2020-04-18T12:15:00+00:00")]
    win_outage = extract_window_from_arrays(ts, cols, planned_outage_windows=outages)
    assert win_outage.in_planned_outage is True
    assert win_outage.anomaly_score == 0.0
    assert win_outage.extra["raw_anomaly_score"] >= 6.0

    # Non-overlapping outage does NOT mute
    later_outage = [("2020-04-18T13:00:00+00:00", "2020-04-18T14:00:00+00:00")]
    win_other = extract_window_from_arrays(ts, cols, planned_outage_windows=later_outage)
    assert win_other.in_planned_outage is False
    assert win_other.anomaly_score >= 6.0


def test_stuck_sensor_idle_vs_non_idle_rules() -> None:
    ts, cols = _make_healthy_arrays(n=30)
    # Idle motor: constant Motor_current=0.04 and TP2=-0.012 should NOT trigger stuck_sensors
    cols["Motor_current"] = np.full(30, 0.04)
    cols["TP2"] = np.full(30, -0.012)
    cols["DV_pressure"] = np.full(30, -0.02)
    cols["COMP"] = np.ones(30)
    win_idle = extract_window_from_arrays(ts, cols)
    assert win_idle.stuck_sensors == []
    assert win_idle.sensor_health_ok is True

    # Oil_temperature frozen even during idle MUST trigger stuck_sensors
    cols_oil_stuck = {k: v.copy() for k, v in cols.items()}
    cols_oil_stuck["Oil_temperature"] = np.full(30, 58.25)
    win_oil = extract_window_from_arrays(ts, cols_oil_stuck)
    assert "Oil_temperature" in win_oil.stuck_sensors
    assert win_oil.sensor_health_ok is False
    assert win_oil.anomaly_score == 0.0

    # Non-idle motor with frozen TP3 MUST trigger stuck_sensors
    ts2, cols2 = _make_healthy_arrays(n=30)
    cols2["TP3"] = np.full(30, 9.0)
    win_tp3 = extract_window_from_arrays(ts2, cols2)
    assert "TP3" in win_tp3.stuck_sensors
    assert win_tp3.sensor_health_ok is False


def test_extract_feature_windows_sliding_and_time_filter(tmp_path: Path) -> None:
    # 60 minutes (360 samples at 10s) -> 4 windows of 30m with 10m stride
    start_dt = datetime(2020, 4, 18, 0, 0, 0, tzinfo=timezone.utc)
    ts, cols = _make_healthy_arrays(n=360, start_dt=start_dt, step_sec=10.0)
    # Make last 30 minutes anomalous (with realistic sensor jitter)
    cols["DV_pressure"][180:] = 2.0 + np.linspace(0.0, 0.2, 180)
    cols["Oil_temperature"][180:] = 76.0 + np.linspace(0, 1.5, 180)
    cols["COMP"][180:] = 0.0

    csv_path = tmp_path / "m3_60m.csv"
    pq_path = tmp_path / "m3_60m.parquet"
    _write_metropt_csv(csv_path, ts, cols)
    ingest_metropt3_to_parquet(csv_path, pq_path)

    windows = extract_feature_windows(pq_path, window_minutes=30, stride_minutes=10)
    assert len(windows) == 4
    assert all(w.sample_count == 180 for w in windows)
    assert all(w.packet_gap_ratio == 0.0 for w in windows)
    assert windows[0].anomaly_score < 0.5
    assert windows[-1].anomaly_score > 4.0

    # Time range filtering to the last 30 minutes
    filtered = extract_feature_windows(
        pq_path,
        window_minutes=30,
        stride_minutes=10,
        start_time="2020-04-18T00:30:00+00:00",
        end_time="2020-04-18T00:59:59+00:00",
    )
    assert len(filtered) == 1
    assert filtered[0].sample_count == 180
    assert filtered[0].anomaly_score > 4.0

    # Planned outage only affects windows overlapping [00:45, 01:00]
    outage_wins = extract_feature_windows(
        pq_path,
        window_minutes=30,
        stride_minutes=10,
        planned_outage_windows=[("2020-04-18T00:45:00+00:00", "2020-04-18T01:00:00+00:00")],
    )
    assert outage_wins[0].in_planned_outage is False
    assert outage_wins[-1].in_planned_outage is True
    assert outage_wins[-1].anomaly_score == 0.0


def test_extract_feature_windows_handles_direct_arrow_with_dv_eletric(tmp_path: Path) -> None:
    start_dt = datetime(2020, 5, 1, 0, 0, 0, tzinfo=timezone.utc)
    ts, cols = _make_healthy_arrays(n=60, start_dt=start_dt, step_sec=10.0)
    dts = [datetime.fromtimestamp(float(t), tz=timezone.utc).replace(tzinfo=None) for t in ts]
    table = pa.table(
        {
            "timestamp": pa.array(dts, type=pa.timestamp("us")),
            "TP2": cols["TP2"],
            "TP3": cols["TP3"],
            "H1": cols["H1"],
            "DV_pressure": cols["DV_pressure"],
            "Reservoirs": cols["Reservoirs"],
            "Oil_temperature": cols["Oil_temperature"],
            "Motor_current": cols["Motor_current"],
            "COMP": cols["COMP"],
            "DV_eletric": cols["DV_electric"],
            "LPS": cols["LPS"],
            "Oil_level": cols["Oil_level"],
            "Pressure_switch": cols["Pressure_switch"],
        }
    )
    pq_path = tmp_path / "direct_arrow.parquet"
    pq.write_table(table, pq_path)

    windows = extract_feature_windows(pq_path, window_minutes=30, stride_minutes=10)
    assert len(windows) == 1
    assert windows[0].sample_count == 60
    assert pytest.approx(windows[0].dv_electric_duty_ratio, abs=1e-6) == 0.15


# ---------------------------------------------------------------------------
# OT Chaos Injection
# ---------------------------------------------------------------------------


def test_inject_ot_chaos_all_modes_and_immutability() -> None:
    ts, cols = _make_healthy_arrays(n=180, oil_slope_per_hr=4.0)
    hours = (ts - ts[0]) / 3600.0
    cols["Oil_temperature"] = 60.0 + 4.0 * hours
    orig_ts = ts.copy()
    orig_oil = cols["Oil_temperature"].copy()

    # 1. stuck_sensor
    ts_s, cols_s = inject_ot_chaos(ts, cols, "stuck_sensor", seed=42)
    win_s = extract_window_from_arrays(ts_s, cols_s)
    assert "Oil_temperature" in win_s.stuck_sensors
    assert win_s.sensor_health_ok is False
    assert win_s.anomaly_score == 0.0

    # 2. packet_dropout
    ts_d, cols_d = inject_ot_chaos(ts, cols, "packet_dropout", seed=42)
    win_d = extract_window_from_arrays(ts_d, cols_d)
    assert win_d.packet_gap_ratio >= 0.45
    assert win_d.sensor_health_ok is False
    assert win_d.anomaly_score == 0.0

    # 3. startup_transient
    ts_t, cols_t = inject_ot_chaos(ts, cols, "startup_transient", seed=42)
    win_t = extract_window_from_arrays(ts_t, cols_t)
    assert win_t.startup_transient is True
    assert win_t.motor_current_max > 7.5
    assert win_t.motor_current_mean < 1.5

    # 4. unit_scale_fault
    ts_u, cols_u = inject_ot_chaos(ts, cols, "unit_scale_fault", seed=42)
    win_u = extract_window_from_arrays(ts_u, cols_u)
    assert "TP3" in win_u.extra["out_of_bounds_sensors"]
    assert "Oil_temperature" in win_u.extra["out_of_bounds_sensors"]
    assert win_u.sensor_health_ok is False
    assert win_u.anomaly_score == 0.0

    # 5. late_arrival
    ts_l, cols_l = inject_ot_chaos(ts, cols, "late_arrival", seed=42)
    assert not np.all(np.diff(ts_l) >= 0.0)
    win_l = extract_window_from_arrays(ts_l, cols_l)
    assert win_l.extra["out_of_order_samples"] > 0
    # After internal deterministic sorting, exact oil slope is still recovered
    assert pytest.approx(win_l.oil_temp_slope_per_hr, abs=1e-6) == 4.0

    # Determinism check
    ts_l2, cols_l2 = inject_ot_chaos(ts, cols, "late_arrival", seed=42)
    np.testing.assert_array_equal(ts_l, ts_l2)
    np.testing.assert_array_equal(cols_l["TP3"], cols_l2["TP3"])

    # Inputs must never be mutated
    np.testing.assert_array_equal(ts, orig_ts)
    np.testing.assert_array_equal(cols["Oil_temperature"], orig_oil)

    assert len(CHAOS_MODES) == 5
    with pytest.raises(ValueError, match="Unknown OT chaos mode"):
        inject_ot_chaos(ts, cols, "nonexistent_mode")


# ---------------------------------------------------------------------------
# Strictly Causal Failure Labeling
# ---------------------------------------------------------------------------


def test_label_windows_for_failures_strictly_causal() -> None:
    failure = FailureInterval(
        episode_id="ep_test",
        dataset="metropt3",
        start_time="2020-04-18T12:00:00+00:00",
        end_time="2020-04-18T18:00:00+00:00",
        failure_mode="AIR_LEAK",
        description="Test episode",
    )

    def _win_ending_at(dt: datetime) -> TelemetryFeatureWindow:
        ts, cols = _make_healthy_arrays(n=12, start_dt=dt - timedelta(seconds=110), step_sec=10.0)
        return extract_window_from_arrays(ts, cols)

    end_times = [
        datetime(2020, 4, 17, 23, 59, 59, tzinfo=timezone.utc),  # 12h + 1s before -> 0
        datetime(2020, 4, 18, 0, 0, 0, tzinfo=timezone.utc),     # exactly 12h before -> 1
        datetime(2020, 4, 18, 10, 0, 0, tzinfo=timezone.utc),    # 2h before -> 1
        datetime(2020, 4, 18, 12, 0, 0, tzinfo=timezone.utc),    # exact failure start -> 1
        datetime(2020, 4, 18, 15, 0, 0, tzinfo=timezone.utc),    # active mid-failure -> 1
        datetime(2020, 4, 18, 18, 0, 0, tzinfo=timezone.utc),    # exact failure end -> 1
        datetime(2020, 4, 18, 18, 0, 1, tzinfo=timezone.utc),    # 1s after recovery -> 0
        datetime(2020, 4, 19, 0, 0, 0, tzinfo=timezone.utc),     # well after recovery -> 0
    ]
    windows = [_win_ending_at(dt) for dt in end_times]
    labels = label_windows_for_failures(windows, [failure], horizon_hours=12.0)

    assert labels.dtype == np.int64
    np.testing.assert_array_equal(labels, np.array([0, 1, 1, 1, 1, 1, 0, 0], dtype=np.int64))

    # Empty inputs
    assert label_windows_for_failures([], [failure]).size == 0
    np.testing.assert_array_equal(
        label_windows_for_failures(windows, []),
        np.zeros(len(windows), dtype=np.int64),
    )
