"""MetroPT-3/2 Parquet ingestion, deterministic OT feature extraction, and chaos injection."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
from pydantic import BaseModel

from fieldgraph.types import TelemetryFeatureWindow, parse_iso, to_iso

CANONICAL_ANALOG_COLS: tuple[str, ...] = (
    "TP2",
    "TP3",
    "H1",
    "DV_pressure",
    "Reservoirs",
    "Oil_temperature",
    "Motor_current",
)

CANONICAL_DIGITAL_COLS: tuple[str, ...] = (
    "COMP",
    "DV_electric",
    "Towers",
    "MPG",
    "LPS",
    "Pressure_switch",
    "Oil_level",
    "Caudal_impulses",
)

CANONICAL_COLUMNS: tuple[str, ...] = (
    "timestamp",
    *CANONICAL_ANALOG_COLS,
    *CANONICAL_DIGITAL_COLS,
)

# Column aliases observed across MetroPT releases (e.g. DV_eletric typo in raw CSVs)
_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "DV_electric": ("DV_electric", "DV_eletric"),
}

# Analog channels monitored for stuck-sensor faults
_STUCK_CHECK_CHANNELS: tuple[str, ...] = (
    "TP2",
    "TP3",
    "Oil_temperature",
    "Motor_current",
    "DV_pressure",
)

CHAOS_MODES: tuple[str, ...] = (
    "stuck_sensor",
    "packet_dropout",
    "startup_transient",
    "unit_scale_fault",
    "late_arrival",
)


class FailureInterval(BaseModel):
    """Documented ground-truth APU failure episode in MetroPT-3 or MetroPT-2."""

    episode_id: str
    dataset: str
    start_time: str
    end_time: str
    failure_mode: str
    description: str
    lps_trigger_time: str | None = None


METROPT3_FAILURES: list[FailureInterval] = [
    FailureInterval(
        episode_id="m3_ep1",
        dataset="metropt3",
        start_time="2020-04-18T00:00:00+00:00",
        end_time="2020-04-18T23:59:59+00:00",
        failure_mode="AIR_LEAK",
        description="High-stress air leak in pneumatic APU (elevated DV_pressure and continuous compressor loading).",
    ),
    FailureInterval(
        episode_id="m3_ep2",
        dataset="metropt3",
        start_time="2020-05-29T23:30:00+00:00",
        end_time="2020-05-30T06:00:00+00:00",
        failure_mode="AIR_LEAK",
        description="High-stress air leak in pneumatic APU (MetroPT-3 May 2020 failure episode).",
    ),
    FailureInterval(
        episode_id="m3_ep3",
        dataset="metropt3",
        start_time="2020-06-05T10:00:00+00:00",
        end_time="2020-06-07T14:30:00+00:00",
        failure_mode="AIR_LEAK",
        description="Prolonged air leak in pneumatic APU (MetroPT-3 June 2020 failure episode).",
    ),
    FailureInterval(
        episode_id="m3_ep4",
        dataset="metropt3",
        start_time="2020-07-15T14:30:00+00:00",
        end_time="2020-07-15T19:00:00+00:00",
        failure_mode="AIR_LEAK",
        description="Air leak in pneumatic APU (MetroPT-3 July 2020 failure episode).",
    ),
]

METROPT2_FAILURES: list[FailureInterval] = [
    FailureInterval(
        episode_id="m2_ep1",
        dataset="metropt2",
        start_time="2022-06-04T10:19:24+00:00",
        end_time="2022-06-04T14:22:39+00:00",
        failure_mode="AIR_LEAK",
        description="Air leak in pneumatic APU with low-pressure switch trigger (MetroPT-2 June 2022).",
        lps_trigger_time="2022-06-04T11:26:01+00:00",
    ),
    FailureInterval(
        episode_id="m2_ep2",
        dataset="metropt2",
        start_time="2022-07-11T10:10:18+00:00",
        end_time="2022-07-14T10:22:08+00:00",
        failure_mode="OIL_LEAK",
        description="Compressor oil leak leading to low oil level and eventual LPS trigger (MetroPT-2 July 2022).",
        lps_trigger_time="2022-07-13T19:43:52+00:00",
    ),
]

RAW_PLC_TAG_MAP: dict[str, dict[str, Any]] = {
    "APU01_PT_TP2": {
        "column": "TP2",
        "sensor_id": "sensor_apu01_tp2",
        "unit": "bar",
        "bounds": (-0.5, 12.0),
        "description": "Compressor discharge pressure (TP2)",
    },
    "APU01_PT_TP3": {
        "column": "TP3",
        "sensor_id": "sensor_apu01_tp3",
        "unit": "bar",
        "bounds": (-0.5, 12.0),
        "description": "Pneumatic panel pressure (TP3)",
    },
    "APU01_TT_OIL": {
        "column": "Oil_temperature",
        "sensor_id": "sensor_apu01_oil_temp",
        "unit": "degC",
        "bounds": (-10.0, 130.0),
        "description": "Compressor oil temperature",
    },
    "APU01_IT_MOTOR": {
        "column": "Motor_current",
        "sensor_id": "sensor_apu01_motor_current",
        "unit": "A",
        "bounds": (-0.5, 15.0),
        "description": "Three-phase compressor motor current",
    },
    "APU01_DI_LPS": {
        "column": "LPS",
        "sensor_id": "sensor_apu01_lps",
        "unit": "bool",
        "bounds": (0.0, 1.0),
        "description": "Low pressure switch alarm (< 7 bar)",
    },
    "APU01_DI_OIL_LVL": {
        "column": "Oil_level",
        "sensor_id": "sensor_apu01_oil_level",
        "unit": "bool",
        "bounds": (0.0, 1.0),
        "description": "Oil level digital indicator (0 = low oil)",
    },
    "APU01_PT_DV": {
        "column": "DV_pressure",
        "sensor_id": "sensor_apu01_dv_pressure",
        "unit": "bar",
        "bounds": (-0.5, 12.0),
        "description": "Air-dryer tower discharge pressure drop (DV_pressure)",
    },
}

_BOUNDS_BY_COLUMN: dict[str, tuple[float, float]] = {
    meta["column"]: tuple(meta["bounds"]) for meta in RAW_PLC_TAG_MAP.values()
}


def _sql_quote_path(path: Path) -> str:
    return "'" + str(path).replace("'", "''") + "'"


def _sql_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _resolve_csv_columns(con: duckdb.DuckDBPyConnection, csv_path: Path) -> dict[str, str]:
    """Inspect a MetroPT CSV header via DuckDB and map lowercase names to raw column names."""
    quoted = _sql_quote_path(csv_path)
    desc = con.execute(
        f"DESCRIBE SELECT * FROM read_csv_auto({quoted}, ignore_errors=true, sample_size=1000)"
    ).fetchall()
    return {str(row[0]).strip().lower(): str(row[0]) for row in desc}


def _select_expr_for_col(
    canonical: str,
    raw_by_lower: dict[str, str],
    agg: str | None = None,
) -> str:
    """Build a DuckDB SELECT expression normalizing column names and handling aliases/defaults."""
    candidates = _COLUMN_ALIASES.get(canonical, (canonical,))
    matched_raw: str | None = None
    for cand in candidates:
        raw = raw_by_lower.get(cand.lower())
        if raw is not None:
            matched_raw = raw
            break

    if matched_raw is None:
        default_val = 1.0 if canonical in ("COMP", "Oil_level", "Pressure_switch") else 0.0
        expr = f"CAST({default_val} AS DOUBLE)"
    else:
        expr = f"TRY_CAST({_sql_ident(matched_raw)} AS DOUBLE)"

    if agg is not None:
        expr = f"{agg}({expr})"
    return f"{expr} AS {_sql_ident(canonical)}"


def _parquet_summary(
    con: duckdb.DuckDBPyConnection,
    out_parquet: Path,
    elapsed_ms: float,
) -> dict[str, Any]:
    quoted_out = _sql_quote_path(out_parquet)
    rows, tmin, tmax = con.execute(
        f"SELECT COUNT(*), MIN(timestamp), MAX(timestamp) FROM read_parquet({quoted_out})"
    ).fetchone()
    return {
        "rows": int(rows or 0),
        "start_time": to_iso(tmin) if tmin is not None else None,
        "end_time": to_iso(tmax) if tmax is not None else None,
        "size_bytes": int(out_parquet.stat().st_size) if out_parquet.exists() else 0,
        "elapsed_ms": round(elapsed_ms, 2),
    }


def ingest_metropt3_to_parquet(csv_path: Path, out_parquet: Path) -> dict[str, Any]:
    """Convert a MetroPT-3 CSV to normalized Zstd-compressed Parquet using DuckDB."""
    csv_path = Path(csv_path)
    out_parquet = Path(out_parquet)
    if not csv_path.exists():
        raise FileNotFoundError(f"MetroPT-3 CSV not found: {csv_path}")
    out_parquet.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    con = duckdb.connect()
    try:
        raw_by_lower = _resolve_csv_columns(con, csv_path)
        ts_raw = raw_by_lower.get("timestamp")
        if ts_raw is None:
            raise ValueError(f"CSV {csv_path} is missing required 'timestamp' column")

        select_parts = [f"TRY_CAST({_sql_ident(ts_raw)} AS TIMESTAMP) AS timestamp"]
        for col in (*CANONICAL_ANALOG_COLS, *CANONICAL_DIGITAL_COLS):
            select_parts.append(_select_expr_for_col(col, raw_by_lower))

        quoted_in = _sql_quote_path(csv_path)
        quoted_out = _sql_quote_path(out_parquet)
        query = f"""
            COPY (
                SELECT {", ".join(select_parts)}
                FROM read_csv_auto({quoted_in}, ignore_errors=true)
                WHERE TRY_CAST({_sql_ident(ts_raw)} AS TIMESTAMP) IS NOT NULL
                ORDER BY timestamp ASC
            ) TO {quoted_out} (FORMAT PARQUET, COMPRESSION ZSTD)
        """
        con.execute(query)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return _parquet_summary(con, out_parquet, elapsed_ms)
    finally:
        con.close()


def ingest_metropt2_to_parquet(
    csv_path: Path,
    out_parquet: Path,
    downsample_sec: int = 10,
) -> dict[str, Any]:
    """Downsample 1 Hz MetroPT-2 CSV into aligned N-second Zstd Parquet via DuckDB time_bucket."""
    if downsample_sec < 1:
        raise ValueError(f"downsample_sec must be >= 1, got {downsample_sec}")
    csv_path = Path(csv_path)
    out_parquet = Path(out_parquet)
    if not csv_path.exists():
        raise FileNotFoundError(f"MetroPT-2 CSV not found: {csv_path}")
    out_parquet.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    con = duckdb.connect()
    try:
        raw_by_lower = _resolve_csv_columns(con, csv_path)
        ts_raw = raw_by_lower.get("timestamp")
        if ts_raw is None:
            raise ValueError(f"CSV {csv_path} is missing required 'timestamp' column")

        ts_expr = f"TRY_CAST({_sql_ident(ts_raw)} AS TIMESTAMP)"
        bucket_expr = f"time_bucket(INTERVAL '{int(downsample_sec)} seconds', {ts_expr})"

        select_parts = [f"{bucket_expr} AS timestamp"]
        for col in CANONICAL_ANALOG_COLS:
            select_parts.append(_select_expr_for_col(col, raw_by_lower, agg="AVG"))
        for col in CANONICAL_DIGITAL_COLS:
            # Preserve short alarm pulses on LPS with MAX; use AVG for duty-ratio digital channels
            agg = "MAX" if col == "LPS" else "AVG"
            select_parts.append(_select_expr_for_col(col, raw_by_lower, agg=agg))

        quoted_in = _sql_quote_path(csv_path)
        quoted_out = _sql_quote_path(out_parquet)
        query = f"""
            COPY (
                SELECT {", ".join(select_parts)}
                FROM read_csv_auto({quoted_in}, ignore_errors=true)
                WHERE {ts_expr} IS NOT NULL
                GROUP BY 1
                ORDER BY 1 ASC
            ) TO {quoted_out} (FORMAT PARQUET, COMPRESSION ZSTD)
        """
        con.execute(query)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return _parquet_summary(con, out_parquet, elapsed_ms)
    finally:
        con.close()


def _safe_stat(arr: np.ndarray, fn: Any, default: float = 0.0) -> float:
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return default
    return float(fn(finite))


def _get_col_array(
    cols: dict[str, np.ndarray],
    name: str,
    n: int,
    default: float = 0.0,
) -> np.ndarray:
    for candidate in _COLUMN_ALIASES.get(name, (name,)):
        if candidate in cols:
            arr = np.asarray(cols[candidate], dtype=np.float64)
            if arr.shape[0] != n:
                raise ValueError(
                    f"Column {candidate!r} length {arr.shape[0]} does not match timestamps length {n}"
                )
            return arr
    return np.full(n, default, dtype=np.float64)


def _parse_outage_windows(
    planned_outage_windows: list[tuple[str, str]] | None,
) -> list[tuple[float, float]]:
    if not planned_outage_windows:
        return []
    parsed: list[tuple[float, float]] = []
    for start_iso, end_iso in planned_outage_windows:
        s = parse_iso(start_iso).timestamp()
        e = parse_iso(end_iso).timestamp()
        parsed.append((min(s, e), max(s, e)))
    return parsed


def _overlaps_any(
    w_start: float,
    w_end: float,
    intervals: list[tuple[float, float]],
) -> bool:
    for iv_start, iv_end in intervals:
        if w_start == w_end:
            if iv_start <= w_start <= iv_end:
                return True
        elif w_start < iv_end and w_end > iv_start:
            return True
    return False


def _extract_window_core(
    timestamps_s: np.ndarray,
    cols: dict[str, np.ndarray],
    dataset: str,
    asset_id: str,
    parsed_outages: list[tuple[float, float]],
    expected_duration_s: float | None = None,
) -> TelemetryFeatureWindow:
    ts = np.asarray(timestamps_s, dtype=np.float64)
    n = int(ts.shape[0])
    if n == 0:
        raise ValueError("Cannot extract feature window from empty timestamps array")

    # Detect and sort out-of-order / late-arrival telemetry deterministically
    out_of_order_samples = int(np.sum(np.diff(ts) < 0.0)) if n > 1 else 0
    if out_of_order_samples > 0:
        order = np.argsort(ts, kind="mergesort")
        ts = ts[order]
    else:
        order = None

    def _col(name: str, default: float = 0.0) -> np.ndarray:
        arr = _get_col_array(cols, name, n, default=default)
        return arr[order] if order is not None else arr

    tp2 = _col("TP2", 0.0)
    tp3 = _col("TP3", 0.0)
    h1 = _col("H1", 0.0)
    dv_pressure = _col("DV_pressure", 0.0)
    reservoirs = _col("Reservoirs", 0.0)
    oil_temp = _col("Oil_temperature", 0.0)
    motor_current = _col("Motor_current", 0.0)
    comp = _col("COMP", 1.0)
    dv_electric = _col("DV_electric", 0.0)
    lps = _col("LPS", 0.0)
    oil_level = _col("Oil_level", 1.0)
    pressure_switch = _col("Pressure_switch", 1.0)

    w_start_s = float(ts[0])
    w_end_s = float(ts[-1])
    window_start = datetime.fromtimestamp(w_start_s, tz=timezone.utc).isoformat()
    window_end = datetime.fromtimestamp(w_end_s, tz=timezone.utc).isoformat()

    tp2_mean = _safe_stat(tp2, np.mean)
    tp2_std = _safe_stat(tp2, np.std)
    tp3_mean = _safe_stat(tp3, np.mean)
    tp3_min = _safe_stat(tp3, np.min)
    h1_mean = _safe_stat(h1, np.mean)
    dv_pressure_mean = _safe_stat(dv_pressure, np.mean)
    dv_pressure_max = _safe_stat(dv_pressure, np.max)
    reservoirs_mean = _safe_stat(reservoirs, np.mean)
    oil_temp_mean = _safe_stat(oil_temp, np.mean)
    oil_temp_max = _safe_stat(oil_temp, np.max)
    motor_current_mean = _safe_stat(motor_current, np.mean)
    motor_current_max = _safe_stat(motor_current, np.max)
    motor_current_std = _safe_stat(motor_current, np.std)

    # Linear OLS slope of oil temperature (degC / hour)
    oil_mask = np.isfinite(ts) & np.isfinite(oil_temp)
    if int(np.sum(oil_mask)) >= 2:
        x_hr = (ts[oil_mask] - ts[oil_mask][0]) / 3600.0
        y_oil = oil_temp[oil_mask]
        x_centered = x_hr - float(np.mean(x_hr))
        denom = float(np.dot(x_centered, x_centered))
        if denom > 1e-12:
            y_centered = y_oil - float(np.mean(y_oil))
            oil_temp_slope_per_hr = float(np.dot(x_centered, y_centered) / denom)
        else:
            oil_temp_slope_per_hr = 0.0
    else:
        oil_temp_slope_per_hr = 0.0

    # Duty ratios (in MetroPT, COMP=0 indicates active intake loading and Oil_level=0 indicates low oil)
    comp_duty_ratio = _safe_stat(1.0 - np.clip(comp, 0.0, 1.0), np.mean)
    dv_electric_duty_ratio = _safe_stat(np.clip(dv_electric, 0.0, 1.0), np.mean)
    lps_active_ratio = _safe_stat(np.clip(lps, 0.0, 1.0), np.mean)
    oil_level_low_ratio = _safe_stat(1.0 - np.clip(oil_level, 0.0, 1.0), np.mean)
    pressure_switch_ratio = _safe_stat(np.clip(pressure_switch, 0.0, 1.0), np.mean)

    # Deterministic Dirty-OT health flags
    channel_arrays = {
        "TP2": tp2,
        "TP3": tp3,
        "Oil_temperature": oil_temp,
        "Motor_current": motor_current,
        "DV_pressure": dv_pressure,
    }
    non_idle_motor = motor_current_max > 0.5 or comp_duty_ratio > 0.05
    stuck_sensors: list[str] = []
    if n >= 12:
        for ch_name in _STUCK_CHECK_CHANNELS:
            if ch_name not in cols:
                continue
            finite = channel_arrays[ch_name][np.isfinite(channel_arrays[ch_name])]
            if finite.size >= 12 and float(np.std(finite)) < 1e-9:
                if ch_name == "Oil_temperature" or non_idle_motor:
                    stuck_sensors.append(ch_name)

    # Physical range check against RAW_PLC_TAG_MAP (catches unit-scale faults like bar->psi or 10x register scaling)
    out_of_bounds_sensors: list[str] = []
    for ch_name, (lo, hi) in _BOUNDS_BY_COLUMN.items():
        if ch_name not in cols:
            continue
        arr = _col(ch_name)
        finite = arr[np.isfinite(arr)]
        if finite.size > 0 and (float(np.min(finite)) < lo or float(np.max(finite)) > hi):
            out_of_bounds_sensors.append(ch_name)

    # Packet gap ratio relative to 10-second cadence
    observed_span_s = max(0.0, w_end_s - w_start_s)
    if expected_duration_s is not None:
        effective_span_s = max(observed_span_s, max(0.0, expected_duration_s - 10.0))
    else:
        effective_span_s = observed_span_s
    expected_samples = max(1.0, (effective_span_s / 10.0) + 1.0)
    packet_gap_ratio = float(np.clip(1.0 - (n / expected_samples), 0.0, 1.0))

    # Startup inrush transient: brief high-current spike during otherwise idle/low-mean operation
    finite_mc = motor_current[np.isfinite(motor_current)]
    spike_count = int(np.sum(finite_mc > 6.5))
    spike_frac = spike_count / max(1, int(finite_mc.size))
    startup_transient = bool(
        motor_current_max > 7.5
        and motor_current_mean < 1.5
        and 1 <= spike_count <= 5
        and spike_frac <= 0.15
    )

    in_planned_outage = _overlaps_any(w_start_s, w_end_s, parsed_outages)
    sensor_health_ok = (
        len(stuck_sensors) == 0
        and packet_gap_ratio < 0.35
        and len(out_of_bounds_sensors) == 0
    )

    # Deterministic physical anomaly score in [0, 10]
    dv_component = min(3.0, max(0.0, dv_pressure_mean - 0.1) * 1.5)
    tp3_component = min(2.5, max(0.0, 8.0 - tp3_min) * 0.8)
    oil_temp_component = min(2.0, max(0.0, oil_temp_mean - 68.0) * 0.15)
    comp_component = min(2.0, max(0.0, comp_duty_ratio - 0.45) * 3.5)
    lps_component = min(3.0, lps_active_ratio * 4.0)
    oil_lvl_component = min(1.5, max(0.0, oil_level_low_ratio - 0.5) * 3.0)
    raw_anomaly_score = float(
        np.clip(
            dv_component
            + tp3_component
            + oil_temp_component
            + comp_component
            + lps_component
            + oil_lvl_component,
            0.0,
            10.0,
        )
    )
    anomaly_score = 0.0 if (in_planned_outage or not sensor_health_ok) else raw_anomaly_score

    extra: dict[str, Any] = {
        "raw_anomaly_score": round(raw_anomaly_score, 4),
        "out_of_order_samples": out_of_order_samples,
        "out_of_bounds_sensors": out_of_bounds_sensors,
    }

    return TelemetryFeatureWindow(
        asset_id=asset_id,
        dataset=dataset,
        window_start=window_start,
        window_end=window_end,
        sample_count=n,
        tp2_mean=tp2_mean,
        tp2_std=tp2_std,
        tp3_mean=tp3_mean,
        tp3_min=tp3_min,
        h1_mean=h1_mean,
        dv_pressure_mean=dv_pressure_mean,
        dv_pressure_max=dv_pressure_max,
        reservoirs_mean=reservoirs_mean,
        oil_temp_mean=oil_temp_mean,
        oil_temp_max=oil_temp_max,
        oil_temp_slope_per_hr=oil_temp_slope_per_hr,
        motor_current_mean=motor_current_mean,
        motor_current_max=motor_current_max,
        motor_current_std=motor_current_std,
        comp_duty_ratio=comp_duty_ratio,
        dv_electric_duty_ratio=dv_electric_duty_ratio,
        lps_active_ratio=lps_active_ratio,
        oil_level_low_ratio=oil_level_low_ratio,
        pressure_switch_ratio=pressure_switch_ratio,
        stuck_sensors=stuck_sensors,
        packet_gap_ratio=packet_gap_ratio,
        startup_transient=startup_transient,
        in_planned_outage=in_planned_outage,
        sensor_health_ok=sensor_health_ok,
        anomaly_score=anomaly_score,
        extra=extra,
    )


def extract_window_from_arrays(
    timestamps_s: np.ndarray,
    cols: dict[str, np.ndarray],
    dataset: str = "metropt3",
    asset_id: str = "apu_primary_01",
    planned_outage_windows: list[tuple[str, str]] | None = None,
) -> TelemetryFeatureWindow:
    """Compute a deterministic TelemetryFeatureWindow vectorially from NumPy arrays."""
    parsed_outages = _parse_outage_windows(planned_outage_windows)
    return _extract_window_core(
        timestamps_s=timestamps_s,
        cols=cols,
        dataset=dataset,
        asset_id=asset_id,
        parsed_outages=parsed_outages,
        expected_duration_s=None,
    )


def extract_feature_windows(
    parquet_path: Path,
    dataset: str = "metropt3",
    asset_id: str = "apu_primary_01",
    window_minutes: int = 30,
    stride_minutes: int = 10,
    start_time: str | None = None,
    end_time: str | None = None,
    planned_outage_windows: list[tuple[str, str]] | None = None,
) -> list[TelemetryFeatureWindow]:
    """Slice a normalized MetroPT Parquet file into sliding TelemetryFeatureWindow objects."""
    if window_minutes <= 0:
        raise ValueError(f"window_minutes must be > 0, got {window_minutes}")
    if stride_minutes <= 0:
        raise ValueError(f"stride_minutes must be > 0, got {stride_minutes}")

    parquet_path = Path(parquet_path)
    if not parquet_path.exists():
        raise FileNotFoundError(f"Parquet file not found: {parquet_path}")

    quoted = _sql_quote_path(parquet_path)
    con = duckdb.connect()
    try:
        desc = con.execute(f"DESCRIBE SELECT * FROM read_parquet({quoted})").fetchall()
        raw_by_lower = {str(row[0]).strip().lower(): str(row[0]) for row in desc}
        ts_raw = raw_by_lower.get("timestamp")
        if ts_raw is None:
            raise ValueError(f"Parquet {parquet_path} is missing required 'timestamp' column")

        select_cols = [f"EPOCH(CAST({_sql_ident(ts_raw)} AS TIMESTAMP)) AS ts_s"]
        present_canonical: list[str] = []
        for col in (*CANONICAL_ANALOG_COLS, *CANONICAL_DIGITAL_COLS):
            for cand in _COLUMN_ALIASES.get(col, (col,)):
                raw = raw_by_lower.get(cand.lower())
                if raw is not None:
                    select_cols.append(f"CAST({_sql_ident(raw)} AS DOUBLE) AS {_sql_ident(col)}")
                    present_canonical.append(col)
                    break

        where_clauses = [f"{_sql_ident(ts_raw)} IS NOT NULL"]
        params: list[Any] = []
        if start_time is not None:
            start_dt = parse_iso(start_time).astimezone(timezone.utc).replace(tzinfo=None)
            where_clauses.append(f"CAST({_sql_ident(ts_raw)} AS TIMESTAMP) >= ?")
            params.append(start_dt)
        if end_time is not None:
            end_dt = parse_iso(end_time).astimezone(timezone.utc).replace(tzinfo=None)
            where_clauses.append(f"CAST({_sql_ident(ts_raw)} AS TIMESTAMP) <= ?")
            params.append(end_dt)

        sql = (
            f"SELECT {', '.join(select_cols)} "
            f"FROM read_parquet({quoted}) "
            f"WHERE {' AND '.join(where_clauses)} "
            f"ORDER BY ts_s ASC"
        )
        rel = con.sql(sql, params=params) if params else con.sql(sql)
        table = (
            rel.to_arrow_table()
            if hasattr(rel, "to_arrow_table")
            else rel.arrow()
        )
    finally:
        con.close()

    if table.num_rows == 0:
        return []

    ts_s = table["ts_s"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    all_cols: dict[str, np.ndarray] = {
        col: table[col].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        for col in present_canonical
    }

    window_s = float(window_minutes) * 60.0
    stride_s = float(stride_minutes) * 60.0
    t_first = float(ts_s[0])
    t_last = float(ts_s[-1])
    span_s = t_last - t_first

    if span_s < max(0.0, window_s - 10.0):
        w_starts = np.array([t_first], dtype=np.float64)
        expected_dur: float | None = None
    else:
        w_starts = np.arange(t_first, t_last - window_s + 10.0 + 1e-6, stride_s, dtype=np.float64)
        expected_dur = window_s

    starts_idx = np.searchsorted(ts_s, w_starts, side="left")
    ends_idx = np.searchsorted(ts_s, w_starts + window_s, side="left")

    parsed_outages = _parse_outage_windows(planned_outage_windows)
    windows: list[TelemetryFeatureWindow] = []
    for s_idx, e_idx in zip(starts_idx, ends_idx):
        s_i = int(s_idx)
        e_i = int(e_idx)
        if e_i <= s_i:
            continue
        ts_slice = ts_s[s_i:e_i]
        cols_slice = {k: arr[s_i:e_i] for k, arr in all_cols.items()}
        windows.append(
            _extract_window_core(
                timestamps_s=ts_slice,
                cols=cols_slice,
                dataset=dataset,
                asset_id=asset_id,
                parsed_outages=parsed_outages,
                expected_duration_s=expected_dur,
            )
        )

    return attach_causal_regime_baselines(windows, lookback_hours=72.0)


def attach_causal_regime_baselines(
    windows: list[TelemetryFeatureWindow],
    *,
    lookback_hours: float = 72.0,
    healthy_duty_cap: float = 0.50,
    min_healthy_samples: int = 6,
) -> list[TelemetryFeatureWindow]:
    """Attach strictly causal trailing healthy-regime baselines to each window's ``extra``.

    For each window ``i`` (grouped per ``asset_id`` and ordered chronologically by
    ``window_end``), computes trailing medians over strictly past windows in
    ``[t_i - lookback_hours, t_i)`` — preferring normal-duty windows
    (``comp_duty_ratio < healthy_duty_cap``) so active failures do not corrupt the
    ambient reference. This enables comparative thermal/load invariants that remain
    stationary across seasonal ambient temperature shifts without any lookahead.
    """
    if not windows:
        return windows

    lookback_s = max(60.0, float(lookback_hours) * 3600.0)
    by_asset: dict[str, list[tuple[float, int]]] = {}
    for idx, w in enumerate(windows):
        ts_end = parse_iso(w.window_end).timestamp()
        by_asset.setdefault(w.asset_id, []).append((ts_end, idx))

    for asset_entries in by_asset.values():
        asset_entries.sort(key=lambda item: item[0])
        n = len(asset_entries)
        ts_arr = np.array([item[0] for item in asset_entries], dtype=np.float64)
        ot_arr = np.array(
            [windows[item[1]].oil_temp_mean for item in asset_entries], dtype=np.float64
        )
        ot_max_arr = np.array(
            [windows[item[1]].oil_temp_max for item in asset_entries], dtype=np.float64
        )
        duty_arr = np.array(
            [windows[item[1]].comp_duty_ratio for item in asset_entries], dtype=np.float64
        )

        left = 0
        for pos in range(n):
            t_cur = ts_arr[pos]
            while left < pos and (t_cur - ts_arr[left]) > lookback_s:
                left += 1

            if pos == left:
                base_ot = float(ot_arr[pos])
                base_ot_max = float(ot_max_arr[pos])
                base_duty = float(duty_arr[pos])
            else:
                h_ot = ot_arr[left:pos]
                h_ot_max = ot_max_arr[left:pos]
                h_duty = duty_arr[left:pos]
                norm_mask = h_duty < healthy_duty_cap
                if int(np.sum(norm_mask)) >= min_healthy_samples:
                    base_ot = float(np.median(h_ot[norm_mask]))
                    base_ot_max = float(np.median(h_ot_max[norm_mask]))
                    base_duty = float(np.median(h_duty[norm_mask]))
                else:
                    base_ot = float(np.median(h_ot))
                    base_ot_max = float(np.median(h_ot_max))
                    base_duty = float(np.median(h_duty))

            orig_idx = asset_entries[pos][1]
            windows[orig_idx].extra["baseline_oil_temp_mean"] = base_ot
            windows[orig_idx].extra["baseline_oil_temp_max"] = base_ot_max
            windows[orig_idx].extra["baseline_comp_duty_ratio"] = base_duty

    return windows


def inject_ot_chaos(
    timestamps_s: np.ndarray,
    cols: dict[str, np.ndarray],
    mode: str,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Inject deterministic Dirty-OT fault modes into telemetry arrays without mutating inputs."""
    if mode not in CHAOS_MODES:
        raise ValueError(f"Unknown OT chaos mode: {mode!r}. Expected one of {CHAOS_MODES}")

    ts_out = np.asarray(timestamps_s, dtype=np.float64).copy()
    cols_out = {k: np.asarray(v, dtype=np.float64).copy() for k, v in cols.items()}
    n = int(ts_out.shape[0])
    if n == 0:
        return ts_out, cols_out

    rng = np.random.default_rng(seed)

    if mode == "stuck_sensor":
        target = next((ch for ch in ("Oil_temperature", "TP3", "TP2", "Motor_current", "DV_pressure") if ch in cols_out), None)
        if target is not None:
            frozen_val = float(cols_out[target][0])
            cols_out[target] = np.full(n, frozen_val, dtype=np.float64)
        return ts_out, cols_out

    if mode == "packet_dropout":
        if n <= 2:
            return ts_out, cols_out
        interior = np.arange(1, n - 1)
        keep_interior_count = max(1, int(round(0.45 * interior.size)))
        kept_interior = np.sort(rng.choice(interior, size=keep_interior_count, replace=False))
        keep_idx = np.concatenate(([0], kept_interior, [n - 1]))
        ts_out = ts_out[keep_idx]
        cols_out = {k: v[keep_idx] for k, v in cols_out.items()}
        return ts_out, cols_out

    if mode == "startup_transient":
        mc = rng.normal(loc=0.25, scale=0.05, size=n).clip(0.02, 0.6)
        spike_count = 2 if n >= 20 else 1
        spike_start = min(2, n - 1)
        spike_end = min(spike_start + spike_count, n)
        mc[spike_start:spike_end] = rng.uniform(8.8, 10.5, size=spike_end - spike_start)
        cols_out["Motor_current"] = mc
        if "COMP" in cols_out:
            cols_out["COMP"] = np.ones(n, dtype=np.float64)
            cols_out["COMP"][spike_start:spike_end] = 0.0
        return ts_out, cols_out

    if mode == "unit_scale_fault":
        if "TP3" in cols_out:
            # Misconfigured PLC scale: bar -> psi (* 14.5038)
            cols_out["TP3"] = cols_out["TP3"] * 14.5038
        if "Oil_temperature" in cols_out:
            # Misconfigured 0.1 degC raw integer register without divisor (* 10)
            cols_out["Oil_temperature"] = cols_out["Oil_temperature"] * 10.0
        if "TP3" not in cols_out and "Oil_temperature" not in cols_out:
            for k in cols_out:
                cols_out[k] = cols_out[k] * 100.0
                break
        return ts_out, cols_out

    if mode == "late_arrival":
        if n <= 2:
            return ts_out, cols_out
        # Delay a subset of earlier packets so they arrive out of chronological order at the tail
        n_late = max(1, int(round(0.25 * n)))
        late_idx = np.sort(rng.choice(np.arange(0, n - 1), size=min(n_late, n - 1), replace=False))
        late_mask = np.zeros(n, dtype=bool)
        late_mask[late_idx] = True
        on_time_idx = np.nonzero(~late_mask)[0]
        rng.shuffle(late_idx)
        perm = np.concatenate((on_time_idx, late_idx))
        ts_out = ts_out[perm]
        cols_out = {k: v[perm] for k, v in cols_out.items()}
        return ts_out, cols_out

    return ts_out, cols_out  # pragma: no cover


def label_windows_for_failures(
    windows: list[TelemetryFeatureWindow],
    failures: list[FailureInterval],
    horizon_hours: float = 12.0,
) -> np.ndarray:
    """Strictly causal binary failure labels for telemetry windows.

    A window is labeled 1 iff a documented failure either:
      - starts within `(window_end, window_end + horizon_hours]`, OR
      - is already active at `window_end` (`start_time <= window_end <= end_time`).
    Otherwise labeled 0 (strictly causal: past ended failures never label later windows).
    """
    if horizon_hours < 0.0:
        raise ValueError(f"horizon_hours must be >= 0, got {horizon_hours}")

    n = len(windows)
    labels = np.zeros(n, dtype=np.int64)
    if n == 0 or not failures:
        return labels

    horizon_s = float(horizon_hours) * 3600.0
    parsed_failures = [
        (parse_iso(f.start_time).timestamp(), parse_iso(f.end_time).timestamp())
        for f in failures
    ]

    for idx, w in enumerate(windows):
        w_end = parse_iso(w.window_end).timestamp()
        for f_start, f_end in parsed_failures:
            is_active = f_start <= w_end <= f_end
            starts_within_horizon = w_end < f_start <= (w_end + horizon_s)
            if is_active or starts_within_horizon:
                labels[idx] = 1
                break

    return labels


__all__ = [
    "CANONICAL_ANALOG_COLS",
    "CANONICAL_COLUMNS",
    "CANONICAL_DIGITAL_COLS",
    "CHAOS_MODES",
    "FailureInterval",
    "METROPT2_FAILURES",
    "METROPT3_FAILURES",
    "RAW_PLC_TAG_MAP",
    "extract_feature_windows",
    "attach_causal_regime_baselines",
    "extract_window_from_arrays",
    "ingest_metropt2_to_parquet",
    "ingest_metropt3_to_parquet",
    "inject_ot_chaos",
    "label_windows_for_failures",
]
