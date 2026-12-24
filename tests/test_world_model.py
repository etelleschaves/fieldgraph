"""Unit tests for fieldgraph.world_model."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from fieldgraph.types import InterventionAction, TelemetryFeatureWindow
from fieldgraph.world_model import (
    FEATURE_NAMES,
    ConformalWorldModel,
    build_supervised_dataset,
    window_to_features,
)


@dataclass
class _MockFailureInterval:
    start_time: str
    end_time: str
    asset_id: str | None = None


def _make_window(
    ts_end: datetime,
    *,
    asset_id: str = "APU-01",
    dataset: str = "metropt3",
    rng: np.random.Generator | None = None,
    degraded: bool = False,
    oil_leak_ood: bool = False,
    sensor_health_ok: bool = True,
    stuck_sensors: list[str] | None = None,
    packet_gap_ratio: float = 0.0,
    oil_temp_override: float | None = None,
    tp3_min_override: float | None = None,
) -> TelemetryFeatureWindow:
    g = rng if rng is not None else np.random.default_rng(0)

    if oil_leak_ood:
        # Simulated unseen 2022 Oil Leak regime: oil_level_low spikes, high oil temp & slope, LPS active
        oil_temp_mean = 84.0 + float(g.normal(0.0, 1.5))
        oil_temp_slope = 3.8 + float(g.normal(0.0, 0.4))
        tp3_mean = 7.4 + float(g.normal(0.0, 0.2))
        tp3_min = 6.5 + float(g.normal(0.0, 0.2))
        motor_current_mean = 6.9 + float(g.normal(0.0, 0.3))
        comp_duty = 0.92
        dv_duty = 0.85
        lps_active = 0.65
        oil_level_low = 0.85
        pressure_switch = 0.75
    elif degraded:
        oil_temp_mean = 72.0 + float(g.normal(0.0, 1.8))
        oil_temp_slope = 1.4 + float(g.normal(0.0, 0.25))
        tp3_mean = 8.4 + float(g.normal(0.0, 0.15))
        tp3_min = 7.9 + float(g.normal(0.0, 0.15))
        motor_current_mean = 5.4 + float(g.normal(0.0, 0.25))
        comp_duty = 0.68 + float(g.normal(0.0, 0.04))
        dv_duty = 0.55 + float(g.normal(0.0, 0.04))
        lps_active = 0.08 + float(g.uniform(0.0, 0.05))
        oil_level_low = 0.0
        pressure_switch = 0.25 + float(g.normal(0.0, 0.03))
    else:
        oil_temp_mean = 60.0 + float(g.normal(0.0, 2.0))
        oil_temp_slope = 0.05 + float(g.normal(0.0, 0.15))
        tp3_mean = 9.0 + float(g.normal(0.0, 0.12))
        tp3_min = 8.7 + float(g.normal(0.0, 0.12))
        motor_current_mean = 3.8 + float(g.normal(0.0, 0.25))
        comp_duty = 0.35 + float(g.normal(0.0, 0.05))
        dv_duty = 0.25 + float(g.normal(0.0, 0.04))
        lps_active = 0.0
        oil_level_low = 0.0
        pressure_switch = 0.05 + float(g.uniform(0.0, 0.02))

    if oil_temp_override is not None:
        oil_temp_mean = oil_temp_override
    if tp3_min_override is not None:
        tp3_min = tp3_min_override

    ts_start = ts_end - timedelta(hours=1)
    return TelemetryFeatureWindow(
        asset_id=asset_id,
        dataset=dataset,
        window_start=ts_start.isoformat(),
        window_end=ts_end.isoformat(),
        sample_count=360,
        tp2_mean=max(0.0, 4.2 + float(g.normal(0.0, 0.3))),
        tp2_std=max(0.05, 1.1 + float(g.normal(0.0, 0.1))),
        tp3_mean=tp3_mean,
        tp3_min=tp3_min,
        h1_mean=max(0.0, 3.8 + float(g.normal(0.0, 0.25))),
        dv_pressure_mean=max(0.0, (1.2 if degraded or oil_leak_ood else 0.15) + float(g.normal(0.0, 0.05))),
        dv_pressure_max=max(0.0, (2.4 if degraded or oil_leak_ood else 0.45) + float(g.normal(0.0, 0.1))),
        reservoirs_mean=tp3_mean - 0.05,
        oil_temp_mean=oil_temp_mean,
        oil_temp_max=oil_temp_mean + 2.2,
        oil_temp_slope_per_hr=oil_temp_slope,
        motor_current_mean=motor_current_mean,
        motor_current_max=motor_current_mean + 1.5,
        motor_current_std=0.6 + float(g.uniform(0.0, 0.15)),
        comp_duty_ratio=float(np.clip(comp_duty, 0.0, 1.0)),
        dv_electric_duty_ratio=float(np.clip(dv_duty, 0.0, 1.0)),
        lps_active_ratio=float(np.clip(lps_active, 0.0, 1.0)),
        oil_level_low_ratio=float(np.clip(oil_level_low, 0.0, 1.0)),
        pressure_switch_ratio=float(np.clip(pressure_switch, 0.0, 1.0)),
        stuck_sensors=stuck_sensors or [],
        packet_gap_ratio=packet_gap_ratio,
        sensor_health_ok=sensor_health_ok,
    )


def _generate_exchangeable_dataset(
    n_samples: int,
    seed: int = 123,
    failure_rate: float = 0.18,
) -> tuple[list[TelemetryFeatureWindow], np.ndarray, dict[str, np.ndarray]]:
    """Generate exchangeable synthetic windows + targets with realistic physical dynamics."""
    rng = np.random.default_rng(seed)
    base_time = datetime(2020, 4, 1, 0, 0, tzinfo=timezone.utc)
    windows: list[TelemetryFeatureWindow] = []
    oil_next = np.empty(n_samples, dtype=np.float64)
    tp3_next = np.empty(n_samples, dtype=np.float64)
    haz_y = np.empty(n_samples, dtype=np.int64)

    for i in range(n_samples):
        is_degraded = bool(rng.random() < failure_rate)
        w = _make_window(
            base_time + timedelta(hours=i),
            rng=rng,
            degraded=is_degraded,
        )
        windows.append(w)
        # Future physical state driven by current state + exchangeable noise
        oil_next[i] = (
            w.oil_temp_mean
            + 1.8 * w.oil_temp_slope_per_hr
            + 3.5 * w.comp_duty_ratio
            + float(rng.normal(0.0, 1.2))
        )
        tp3_next[i] = (
            w.tp3_min
            - 0.25 * w.dv_pressure_mean
            + float(rng.normal(0.0, 0.12))
        )
        haz_y[i] = 1 if is_degraded else 0

    X = np.vstack([window_to_features(w) for w in windows])
    return windows, X, {
        "oil_temp_next": oil_next,
        "tp3_min_next": tp3_next,
        "hazard_y": haz_y,
    }


def test_window_to_features_deterministic_order() -> None:
    assert len(FEATURE_NAMES) == 19
    ts = datetime(2020, 5, 1, 12, 0, tzinfo=timezone.utc)
    w = _make_window(ts, rng=np.random.default_rng(7))
    v1 = window_to_features(w)
    v2 = window_to_features(w)
    assert v1.dtype == np.float64
    assert v1.shape == (len(FEATURE_NAMES),)
    np.testing.assert_array_equal(v1, v2)
    for idx, name in enumerate(FEATURE_NAMES):
        assert v1[idx] == pytest.approx(getattr(w, name))


def test_build_supervised_dataset_causal_pairing_and_failure_formats() -> None:
    base = datetime(2020, 6, 1, 0, 0, tzinfo=timezone.utc)
    rng = np.random.default_rng(42)

    # 30 hourly windows for APU-01 with known temperatures/pressures
    windows = [
        _make_window(
            base + timedelta(hours=h),
            asset_id="APU-01",
            rng=rng,
            oil_temp_override=50.0 + float(h),
            tp3_min_override=9.0 - 0.02 * float(h),
        )
        for h in range(30)
    ]
    # Add a second asset to verify cross-asset causal isolation
    windows_b = [
        _make_window(
            base + timedelta(hours=h),
            asset_id="APU-02",
            rng=rng,
            oil_temp_override=100.0 + float(h),
            tp3_min_override=8.0,
        )
        for h in range(15)
    ]
    # Shuffle input order to verify chronological sorting
    all_windows = list(reversed(windows)) + windows_b

    # Failure 1 (dataclass object): starts at h=15, ends at h=17 for APU-01
    # Failure 2 (plain dict): starts at h=24, ends at h=25 for APU-01
    failures = [
        _MockFailureInterval(
            start_time=(base + timedelta(hours=15)).isoformat(),
            end_time=(base + timedelta(hours=17)).isoformat(),
            asset_id="APU-01",
        ),
        {
            "start_time": (base + timedelta(hours=24)).isoformat(),
            "end_time": (base + timedelta(hours=25)).isoformat(),
            "asset_id": "APU-01",
        },
    ]

    X, targets = build_supervised_dataset(
        all_windows, failures, horizon_hours=12.0, tolerance_hours=2.0
    )

    # For APU-01: h in [0..17] have exact +12h window (18 pairs); h=18..19 have h=29 within 2h tolerance -> +2 pairs
    # For APU-02: h in [0..2] have exact +12h (3 pairs); h=3..4 have h=14 within 2h tolerance -> +2 pairs
    assert X.shape[1] == len(FEATURE_NAMES)
    assert len(X) == len(targets["oil_temp_next"]) == len(targets["tp3_min_next"]) == len(targets["hazard_y"])

    # Verify exact causal pairing for APU-01 windows with horizon=12h, tolerance=0.5h
    X_exact, t_exact = build_supervised_dataset(
        windows, failures, horizon_hours=12.0, tolerance_hours=0.5
    )
    assert len(X_exact) == 18  # h = 0..17 paired strictly with h + 12 = 12..29
    for h in range(18):
        assert t_exact["oil_temp_next"][h] == pytest.approx(50.0 + (h + 12))
        assert t_exact["tp3_min_next"][h] == pytest.approx(9.0 - 0.02 * (h + 12))
        # Failure 1: [15, 17]. Starts in (h, h+12] iff 3 <= h < 15; active at h iff 15 <= h <= 17.
        # Failure 2: [24, 25]. Starts in (h, h+12] iff 12 <= h < 24.
        # Combined positive set for h in 0..17: h in [3..17]!
        expected_haz = 1 if h >= 3 else 0
        assert t_exact["hazard_y"][h] == expected_haz


def test_fit_and_exchangeable_conformal_coverage() -> None:
    alpha = 0.10
    _, X_train, t_train = _generate_exchangeable_dataset(450, seed=10)
    _, X_cal, t_cal = _generate_exchangeable_dataset(250, seed=20)
    test_windows, _, t_test = _generate_exchangeable_dataset(400, seed=30)

    model = ConformalWorldModel(alpha=alpha, horizon_hours=12.0, random_state=42)
    model.fit(X_train, t_train, cal_X=X_cal, cal_targets=t_cal)

    assert model.q_oil_temp > 0.0
    assert model.q_tp3_min > 0.0
    assert model.ood_threshold > 0.0

    metrics = model.evaluate_calibration(test_windows, t_test)
    min_expected_coverage = 1.0 - alpha - 0.05  # >= 0.85 for alpha=0.10
    assert metrics["oil_temp_coverage"] >= min_expected_coverage
    assert metrics["tp3_min_coverage"] >= min_expected_coverage
    assert metrics["hazard_coverage"] >= min_expected_coverage
    assert metrics["hazard_auroc"] > 0.90
    assert metrics["hazard_recall"] > 0.80
    assert metrics["hazard_brier"] < 0.15

    # Healthy in-distribution test windows should have low OOD false-positive rate
    healthy_mask = t_test["hazard_y"] == 0
    healthy_windows = [w for w, ok in zip(test_windows, healthy_mask, strict=True) if ok]
    healthy_targets = {k: v[healthy_mask] for k, v in t_test.items()}
    healthy_metrics = model.evaluate_calibration(healthy_windows, healthy_targets)
    assert healthy_metrics["oil_temp_coverage"] >= min_expected_coverage
    assert healthy_metrics["tp3_min_coverage"] >= min_expected_coverage
    assert healthy_metrics["ood_flag_rate"] < 0.08

    # Also verify evaluate_calibration works directly on a 2D numpy feature array
    X_healthy = np.vstack([window_to_features(w) for w in healthy_windows])
    arr_metrics = model.evaluate_calibration(X_healthy, healthy_targets)
    assert arr_metrics["oil_temp_coverage"] == pytest.approx(healthy_metrics["oil_temp_coverage"])
    assert arr_metrics["ood_flag_rate"] == pytest.approx(healthy_metrics["ood_flag_rate"])


def test_fit_auto_chronological_split_and_single_class_fallback() -> None:
    _, X, targets = _generate_exchangeable_dataset(160, seed=55, failure_rate=0.0)
    assert np.all(targets["hazard_y"] == 0)

    model = ConformalWorldModel(alpha=0.10)
    model.fit(X, targets)

    w = _make_window(datetime(2020, 7, 1, 0, 0, tzinfo=timezone.utc), rng=np.random.default_rng(1))
    forecast = model.predict_counterfactuals(w)
    assert len(forecast.counterfactuals) == 4
    assert forecast.counterfactuals[0].hazard_prob == pytest.approx(0.0)


def test_ood_oil_leak_widens_intervals_and_abstains() -> None:
    _, X_train, t_train = _generate_exchangeable_dataset(350, seed=101)
    _, X_cal, t_cal = _generate_exchangeable_dataset(250, seed=102)

    model = ConformalWorldModel(alpha=0.10, random_state=42)
    model.fit(X_train, t_train, cal_X=X_cal, cal_targets=t_cal)

    ts = datetime(2022, 2, 15, 8, 0, tzinfo=timezone.utc)
    w_id = _make_window(ts, rng=np.random.default_rng(11), degraded=False)
    w_ood = _make_window(ts, rng=np.random.default_rng(12), oil_leak_ood=True)

    f_id = model.predict_counterfactuals(w_id)
    f_ood = model.predict_counterfactuals(w_ood)

    assert f_id.ood_distance <= f_id.ood_threshold
    assert f_id.abstain_recommended is False
    assert f_id.abstain_reason is None

    assert f_ood.ood_distance > f_ood.ood_threshold
    assert f_ood.abstain_recommended is True
    assert f_ood.abstain_reason is not None
    assert "OOD regime detected" in f_ood.abstain_reason
    assert "Mahalanobis=" in f_ood.abstain_reason

    # Verify proportional conformal interval widening on OOD regime
    expected_scale = min(3.0, f_ood.ood_distance / f_ood.ood_threshold)
    assert expected_scale > 1.0

    id_oil_w = f_id.counterfactuals[0].oil_temp_interval[1] - f_id.counterfactuals[0].oil_temp_interval[0]
    ood_oil_w = f_ood.counterfactuals[0].oil_temp_interval[1] - f_ood.counterfactuals[0].oil_temp_interval[0]
    assert ood_oil_w > id_oil_w
    assert ood_oil_w == pytest.approx(id_oil_w * expected_scale, rel=1e-6)

    # Also verify high OOD flag rate in evaluate_calibration on shifted Oil Leak batch
    ood_batch = [
        _make_window(ts + timedelta(hours=k), rng=np.random.default_rng(200 + k), oil_leak_ood=True)
        for k in range(30)
    ]
    ood_targets = {
        "oil_temp_next": np.full(30, 86.0),
        "tp3_min_next": np.full(30, 6.4),
        "hazard_y": np.ones(30, dtype=np.int64),
    }
    ood_metrics = model.evaluate_calibration(ood_batch, ood_targets)
    assert ood_metrics["ood_flag_rate"] > 0.95


def test_unhealthy_sensor_triggers_abstention() -> None:
    _, X_train, t_train = _generate_exchangeable_dataset(250, seed=301)
    _, X_cal, t_cal = _generate_exchangeable_dataset(150, seed=302)
    model = ConformalWorldModel(alpha=0.10)
    model.fit(X_train, t_train, cal_X=X_cal, cal_targets=t_cal)

    ts = datetime(2020, 8, 1, 6, 0, tzinfo=timezone.utc)
    w_bad = _make_window(
        ts,
        rng=np.random.default_rng(7),
        degraded=False,
        sensor_health_ok=False,
        stuck_sensors=["TP3", "Oil_temperature"],
        packet_gap_ratio=0.18,
    )
    forecast = model.predict_counterfactuals(w_bad)
    assert forecast.abstain_recommended is True
    assert forecast.abstain_reason is not None
    assert "Unhealthy sensors detected" in forecast.abstain_reason
    assert "TP3" in forecast.abstain_reason
    assert "0.18" in forecast.abstain_reason


def test_counterfactual_monotonicity_and_latency() -> None:
    _, X_train, t_train = _generate_exchangeable_dataset(350, seed=401)
    _, X_cal, t_cal = _generate_exchangeable_dataset(200, seed=402)
    model = ConformalWorldModel(alpha=0.10)
    model.fit(X_train, t_train, cal_X=X_cal, cal_targets=t_cal)

    ts = datetime(2020, 8, 10, 14, 0, tzinfo=timezone.utc)
    w_risky = _make_window(ts, rng=np.random.default_rng(9), degraded=True)

    # Warmup call + latency benchmark
    forecast = model.predict_counterfactuals(
        w_risky,
        horizon_hours=12.0,
        unplanned_outage_cost_usd=18500.0,
        risk_aversion_lambda=0.5,
    )
    by_action = {opt.action: opt for opt in forecast.counterfactuals}
    assert set(by_action.keys()) == {
        InterventionAction.CONTINUE_OPERATION,
        InterventionAction.DERATE_LOAD_30PCT,
        InterventionAction.SWITCH_REDUNDANT_UNIT,
        InterventionAction.SCHEDULED_STOP_NOW,
    }

    c_opt = by_action[InterventionAction.CONTINUE_OPERATION]
    d_opt = by_action[InterventionAction.DERATE_LOAD_30PCT]
    s_opt = by_action[InterventionAction.SWITCH_REDUNDANT_UNIT]
    stop_opt = by_action[InterventionAction.SCHEDULED_STOP_NOW]

    assert c_opt.hazard_prob > 0.5
    assert stop_opt.hazard_prob == pytest.approx(0.0)
    assert stop_opt.hazard_prob < s_opt.hazard_prob < d_opt.hazard_prob < c_opt.hazard_prob
    assert d_opt.predicted_oil_temp < c_opt.predicted_oil_temp

    for opt in forecast.counterfactuals:
        assert opt.risk_adjusted_cost_usd >= opt.expected_cost_usd - 1e-9
        assert opt.oil_temp_interval[0] <= opt.predicted_oil_temp <= opt.oil_temp_interval[1]
        assert opt.tp3_interval[0] <= opt.predicted_tp3_min <= opt.tp3_interval[1]
        assert 0.0 <= opt.hazard_interval[0] <= opt.hazard_prob <= opt.hazard_interval[1] <= 1.0

    # Latency check: must be < 10 ms per single-window prediction
    latencies_ms: list[float] = []
    for _ in range(25):
        t0 = time.perf_counter()
        res = model.predict_counterfactuals(w_risky)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        assert res.inference_ms < 10.0

    assert float(np.median(latencies_ms)) < 5.0
    assert max(latencies_ms) < 10.0


def test_json_save_load_roundtrip(tmp_path: Path) -> None:
    _, X_train, t_train = _generate_exchangeable_dataset(260, seed=501)
    _, X_cal, t_cal = _generate_exchangeable_dataset(140, seed=502)
    model = ConformalWorldModel(alpha=0.10)
    model.fit(X_train, t_train, cal_X=X_cal, cal_targets=t_cal)

    save_path = tmp_path / "artifacts" / "world_model.json"
    written = model.save(save_path)
    assert written == save_path
    assert save_path.exists()

    # Ensure strictly valid UTF-8 JSON (zero pickle/binary payload)
    raw = json.loads(save_path.read_text(encoding="utf-8"))
    assert raw["feature_names"] == list(FEATURE_NAMES)
    assert isinstance(raw["oil_temp_model_str"], str)
    assert isinstance(raw["tp3_min_model_str"], str)
    assert isinstance(raw["hazard_model_str"], str)

    loaded = ConformalWorldModel.load(save_path)
    assert loaded.q_oil_temp == pytest.approx(model.q_oil_temp)
    assert loaded.q_tp3_min == pytest.approx(model.q_tp3_min)
    assert loaded.q_hazard == pytest.approx(model.q_hazard)
    assert loaded.ood_threshold == pytest.approx(model.ood_threshold)
    np.testing.assert_allclose(loaded.ood_mean, model.ood_mean)
    np.testing.assert_allclose(loaded.ood_inv_cov, model.ood_inv_cov)

    ts = datetime(2020, 9, 1, 10, 0, tzinfo=timezone.utc)
    for w in (
        _make_window(ts, rng=np.random.default_rng(1), degraded=False),
        _make_window(ts, rng=np.random.default_rng(2), degraded=True),
        _make_window(ts, rng=np.random.default_rng(3), oil_leak_ood=True),
    ):
        f1 = model.predict_counterfactuals(w)
        f2 = loaded.predict_counterfactuals(w)
        assert f1.ood_distance == pytest.approx(f2.ood_distance, rel=1e-9)
        assert f1.abstain_recommended == f2.abstain_recommended
        assert f1.abstain_reason == f2.abstain_reason
        for o1, o2 in zip(f1.counterfactuals, f2.counterfactuals, strict=True):
            assert o1.action == o2.action
            assert o1.predicted_oil_temp == pytest.approx(o2.predicted_oil_temp, rel=1e-9)
            assert o1.predicted_tp3_min == pytest.approx(o2.predicted_tp3_min, rel=1e-9)
            assert o1.hazard_prob == pytest.approx(o2.hazard_prob, rel=1e-9)
            assert o1.oil_temp_interval == pytest.approx(o2.oil_temp_interval, rel=1e-9)
            assert o1.tp3_interval == pytest.approx(o2.tp3_interval, rel=1e-9)
            assert o1.hazard_interval == pytest.approx(o2.hazard_interval, rel=1e-9)
            assert o1.expected_cost_usd == pytest.approx(o2.expected_cost_usd, rel=1e-9)
            assert o1.risk_adjusted_cost_usd == pytest.approx(o2.risk_adjusted_cost_usd, rel=1e-9)

    # Also verify single-class fallback round-trip
    _, X_single, t_single = _generate_exchangeable_dataset(80, seed=600, failure_rate=0.0)
    m_single = ConformalWorldModel(alpha=0.10).fit(X_single, t_single)
    single_path = tmp_path / "single_class.json"
    m_single.save(single_path)
    m_single_loaded = ConformalWorldModel.load(single_path)
    w_check = _make_window(ts, rng=np.random.default_rng(4))
    assert m_single_loaded.predict_counterfactuals(w_check).counterfactuals[0].hazard_prob == pytest.approx(0.0)


def test_seasonal_ambient_shift_immunity_with_causal_baselines() -> None:
    """Uniform seasonal ambient shift must stay low-hazard while real summer faults escalate."""
    from fieldgraph.metropt import attach_causal_regime_baselines

    train_w, _, t_train = _generate_exchangeable_dataset(360, seed=701)
    cal_w, _, t_cal = _generate_exchangeable_dataset(200, seed=702)
    attach_causal_regime_baselines(train_w, lookback_hours=72.0)
    attach_causal_regime_baselines(cal_w, lookback_hours=72.0)

    X_train = np.vstack([window_to_features(w) for w in train_w])
    X_cal = np.vstack([window_to_features(w) for w in cal_w])
    t_train = dict(t_train)
    t_cal = dict(t_cal)
    t_train["baseline_context"] = np.array(
        [
            [
                w.extra["baseline_oil_temp_mean"],
                w.extra["baseline_oil_temp_max"],
                w.extra["baseline_comp_duty_ratio"],
            ]
            for w in train_w
        ],
        dtype=np.float64,
    )
    t_cal["baseline_context"] = np.array(
        [
            [
                w.extra["baseline_oil_temp_mean"],
                w.extra["baseline_oil_temp_max"],
                w.extra["baseline_comp_duty_ratio"],
            ]
            for w in cal_w
        ],
        dtype=np.float64,
    )

    model = ConformalWorldModel(alpha=0.10, random_state=42)
    model.fit(X_train, t_train, cal_X=X_cal, cal_targets=t_cal)

    # Build a 48-hour summer stream (+12 degC ambient offset on healthy baseline),
    # followed by an actual summer fault (+14 degC above summer baseline + high duty).
    rng = np.random.default_rng(703)
    base_dt = datetime(2020, 7, 10, 0, 0, tzinfo=timezone.utc)
    summer_stream = [
        _make_window(
            base_dt + timedelta(hours=h),
            rng=rng,
            degraded=False,
            oil_temp_override=72.0 + float(rng.normal(0.0, 1.0)),
        )
        for h in range(48)
    ]
    summer_fault = _make_window(
        base_dt + timedelta(hours=48),
        rng=rng,
        degraded=True,
        oil_temp_override=86.0,
    )
    summer_stream.append(summer_fault)
    attach_causal_regime_baselines(summer_stream, lookback_hours=72.0)

    healthy_summer_fc = model.predict_counterfactuals(summer_stream[-2])
    fault_summer_fc = model.predict_counterfactuals(summer_stream[-1])

    p_healthy_summer = healthy_summer_fc.counterfactuals[0].hazard_prob
    p_fault_summer = fault_summer_fc.counterfactuals[0].hazard_prob
    assert p_healthy_summer < 0.10
    assert p_fault_summer > 0.65
    assert p_fault_summer > p_healthy_summer + 0.50


def test_factorized_ood_suppresses_benign_switch_drift_but_escalates_unseen_oil_leak() -> None:
    """Isolated single-switch OOD abstains without inflating MILP hazard; corroborated oil leak escalates."""
    _, X_train, t_train = _generate_exchangeable_dataset(350, seed=801)
    _, X_cal, t_cal = _generate_exchangeable_dataset(220, seed=802)
    model = ConformalWorldModel(alpha=0.10, random_state=42)
    model.fit(X_train, t_train, cal_X=X_cal, cal_targets=t_cal)

    ts = datetime(2020, 8, 12, 10, 0, tzinfo=timezone.utc)
    w_id = _make_window(ts, rng=np.random.default_rng(21), degraded=False)

    # Benign isolated single-switch drift (MetroPT-3 Aug 2020 pattern): oil_level_low=1.0
    # while pressure_switch=1.0 and all pneumatic/thermal channels remain healthy.
    w_benign_ood = w_id.model_copy(
        update={
            "oil_level_low_ratio": 1.0,
            "pressure_switch_ratio": 1.0,
            "extra": {
                "baseline_oil_temp_mean": w_id.oil_temp_mean,
                "baseline_oil_temp_max": w_id.oil_temp_max,
                "baseline_comp_duty_ratio": w_id.comp_duty_ratio,
            },
        }
    )
    # Corroborated physical-fault OOD (MetroPT-2 unseen oil leak): oil_level_low=1.0
    # corroborated by pressure_switch=0.0 and thermal excess above baseline.
    w_fault_ood = w_id.model_copy(
        update={
            "oil_level_low_ratio": 1.0,
            "pressure_switch_ratio": 0.0,
            "oil_temp_mean": w_id.oil_temp_mean + 8.0,
            "oil_temp_max": w_id.oil_temp_max + 8.0,
            "oil_temp_slope_per_hr": 2.5,
            "extra": {
                "baseline_oil_temp_mean": w_id.oil_temp_mean,
                "baseline_oil_temp_max": w_id.oil_temp_max,
                "baseline_comp_duty_ratio": w_id.comp_duty_ratio,
            },
        }
    )

    f_benign = model.predict_counterfactuals(w_benign_ood)
    f_fault = model.predict_counterfactuals(w_fault_ood)

    # Both must honestly flag Mahalanobis OOD and abstain
    assert f_benign.ood_distance > f_benign.ood_threshold
    assert f_benign.abstain_recommended is True
    assert f_benign.abstain_reason is not None
    assert "benign regime/sensor shift" in f_benign.abstain_reason

    assert f_fault.ood_distance > f_fault.ood_threshold
    assert f_fault.abstain_recommended is True
    assert f_fault.abstain_reason is not None
    assert "corroborated physical fault" in f_fault.abstain_reason

    # Hazard upper bound must stay uninflated on benign drift, but widen on corroborated fault OOD
    benign_c = f_benign.counterfactuals[0]
    fault_c = f_fault.counterfactuals[0]
    benign_hw = benign_c.hazard_interval[1] - benign_c.hazard_prob
    fault_hw = fault_c.hazard_interval[1] - fault_c.hazard_prob
    assert benign_hw < 0.08
    assert fault_hw > benign_hw * 1.5


def test_v2_json_serialization_preserves_baselines_and_v1_compat(tmp_path: Path) -> None:
    """v2 artifacts preserve ref_baselines; legacy v1 JSON flag loads cleanly."""
    _, X_train, t_train = _generate_exchangeable_dataset(220, seed=901)
    _, X_cal, t_cal = _generate_exchangeable_dataset(120, seed=902)
    model = ConformalWorldModel(alpha=0.10, random_state=42)
    model.fit(X_train, t_train, cal_X=X_cal, cal_targets=t_cal)

    save_path = tmp_path / "wm_v2.json"
    model.save(save_path)
    raw = json.loads(save_path.read_text(encoding="utf-8"))
    assert raw["format_version"] == 2
    assert raw["uses_comparative_hazard"] is True
    assert len(raw["ref_baselines"]) == 3

    loaded = ConformalWorldModel.load(save_path)
    np.testing.assert_allclose(loaded.ref_baselines, model.ref_baselines)

    ts = datetime(2020, 7, 15, 12, 0, tzinfo=timezone.utc)
    w_ctx = _make_window(ts, rng=np.random.default_rng(9), degraded=True).model_copy(
        update={
            "extra": {
                "baseline_oil_temp_mean": 65.0,
                "baseline_oil_temp_max": 71.0,
                "baseline_comp_duty_ratio": 0.14,
            }
        }
    )
    f1 = model.predict_counterfactuals(w_ctx)
    f2 = loaded.predict_counterfactuals(w_ctx)
    assert f1.counterfactuals[0].hazard_prob == pytest.approx(
        f2.counterfactuals[0].hazard_prob, rel=1e-9
    )
