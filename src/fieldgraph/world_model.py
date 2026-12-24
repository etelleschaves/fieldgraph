"""Fast split-conformal LightGBM world model with Mahalanobis OOD abstention.

Provides deterministic feature extraction from ``TelemetryFeatureWindow``,
strictly causal supervised dataset construction, compact LightGBM regression and
hazard forecasting, finite-sample split conformal calibration, regularized
Mahalanobis out-of-distribution detection with honest interval widening and
abstention, <5 ms counterfactual evaluation across all four ``InterventionAction``
options, and safe JSON-only serialization (zero pickle/joblib).
"""

from __future__ import annotations

import bisect
import json
import time
from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
from scipy.stats import rankdata

from fieldgraph.types import (
    CounterfactualOption,
    InterventionAction,
    TelemetryFeatureWindow,
    WorldForecast,
    parse_iso,
)

FEATURE_NAMES: tuple[str, ...] = (
    "tp2_mean",
    "tp2_std",
    "tp3_mean",
    "tp3_min",
    "h1_mean",
    "dv_pressure_mean",
    "dv_pressure_max",
    "reservoirs_mean",
    "oil_temp_mean",
    "oil_temp_max",
    "oil_temp_slope_per_hr",
    "motor_current_mean",
    "motor_current_max",
    "motor_current_std",
    "comp_duty_ratio",
    "dv_electric_duty_ratio",
    "lps_active_ratio",
    "oil_level_low_ratio",
    "pressure_switch_ratio",
)

_FEATURE_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(FEATURE_NAMES)}

# Comparative, ambient-invariant physical features and first-principles monotonicity
# signs (+1: higher value implies non-decreasing failure hazard; -1: lower value does).
HAZARD_FEATURE_NAMES: tuple[str, ...] = (
    "tp2_frac",
    "tp3_min",
    "tp3_sag",
    "unloaded_deficit",
    "res_gap",
    "dv_pressure_mean",
    "dv_pressure_max",
    "oil_temp_excess",
    "oil_temp_max_excess",
    "oil_temp_slope_per_hr",
    "mc_load_ratio",
    "comp_duty_ratio",
    "comp_duty_excess",
    "dv_electric_duty_ratio",
    "sustained_load",
    "lps_active_ratio",
    "pressure_switch_drop",
    "corroborated_oil_fault",
)

_HAZARD_MONOTONE_CONSTRAINTS: tuple[int, ...] = (
    1,   # tp2_frac
    -1,  # tp3_min
    1,   # tp3_sag
    1,   # unloaded_deficit
    1,   # res_gap
    1,   # dv_pressure_mean
    1,   # dv_pressure_max
    1,   # oil_temp_excess
    1,   # oil_temp_max_excess
    1,   # oil_temp_slope_per_hr
    1,   # mc_load_ratio
    1,   # comp_duty_ratio
    1,   # comp_duty_excess
    1,   # dv_electric_duty_ratio
    1,   # sustained_load
    1,   # lps_active_ratio
    1,   # pressure_switch_drop
    1,   # corroborated_oil_fault
)

# Physical reference constants for MetroPT pneumatic compressor skids
_AMBIENT_OIL_TEMP_C = 35.0
_NOMINAL_TP3_BAR = 9.0

# Direct planned intervention costs (USD)
_DERATE_COST_12H_USD = 450.0
_SWITCH_REDUNDANT_COST_USD = 1800.0
_SCHEDULED_STOP_COST_USD = 3200.0

_SERIALIZATION_FORMAT_VERSION = 2


def _extract_window_baseline(
    w: TelemetryFeatureWindow,
    fallback: np.ndarray,
) -> np.ndarray:
    """Extract optional strictly causal trailing baseline ``(oil_mean, oil_max, duty)``."""
    extra = w.extra
    if "baseline_oil_temp_mean" in extra:
        return np.array(
            [
                float(extra["baseline_oil_temp_mean"]),
                float(extra.get("baseline_oil_temp_max", fallback[1])),
                float(extra.get("baseline_comp_duty_ratio", fallback[2])),
            ],
            dtype=np.float64,
        )
    return fallback.copy()


def _to_comparative_hazard_features(
    X: np.ndarray,
    baselines: np.ndarray | None,
    ref_baselines: np.ndarray,
) -> np.ndarray:
    """Transform raw 19-feature telemetry matrix into 18 comparative physical invariants."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)

    if baselines is None:
        base = np.broadcast_to(ref_baselines.reshape(1, 3), (arr.shape[0], 3))
    else:
        base = np.asarray(baselines, dtype=np.float64)
        if base.ndim == 1:
            base = base.reshape(1, 3)
        nan_mask = ~np.isfinite(base)
        if np.any(nan_mask):
            base = np.where(nan_mask, ref_baselines.reshape(1, 3), base)

    tp2 = arr[:, _FEATURE_INDEX["tp2_mean"]]
    tp3 = arr[:, _FEATURE_INDEX["tp3_mean"]]
    tp3_min = arr[:, _FEATURE_INDEX["tp3_min"]]
    h1 = arr[:, _FEATURE_INDEX["h1_mean"]]
    dv = arr[:, _FEATURE_INDEX["dv_pressure_mean"]]
    dv_max = arr[:, _FEATURE_INDEX["dv_pressure_max"]]
    res = arr[:, _FEATURE_INDEX["reservoirs_mean"]]
    oil = arr[:, _FEATURE_INDEX["oil_temp_mean"]]
    oil_max = arr[:, _FEATURE_INDEX["oil_temp_max"]]
    oil_slp = arr[:, _FEATURE_INDEX["oil_temp_slope_per_hr"]]
    mc = arr[:, _FEATURE_INDEX["motor_current_mean"]]
    mc_max = arr[:, _FEATURE_INDEX["motor_current_max"]]
    duty = arr[:, _FEATURE_INDEX["comp_duty_ratio"]]
    dv_duty = arr[:, _FEATURE_INDEX["dv_electric_duty_ratio"]]
    lps = arr[:, _FEATURE_INDEX["lps_active_ratio"]]
    oil_low = arr[:, _FEATURE_INDEX["oil_level_low_ratio"]]
    psw = arr[:, _FEATURE_INDEX["pressure_switch_ratio"]]

    tp3_safe = np.maximum(tp3, 1.0)
    tp2_frac = tp2 / tp3_safe
    tp3_sag = np.maximum(0.0, tp3 - tp3_min)
    unloaded_deficit = 1.0 - np.clip(h1 / tp3_safe, 0.0, 1.5)
    res_gap = np.abs(tp3 - res)
    oil_excess = oil - base[:, 0]
    oil_max_excess = oil_max - base[:, 1]
    mc_load_ratio = mc / np.maximum(mc_max, 0.5)
    duty_excess = duty - base[:, 2]
    sustained_load = duty * mc_load_ratio
    psw_drop = 1.0 - psw
    corroborated_oil_fault = oil_low * psw_drop

    out = np.column_stack(
        (
            tp2_frac,
            tp3_min,
            tp3_sag,
            unloaded_deficit,
            res_gap,
            dv,
            dv_max,
            oil_excess,
            oil_max_excess,
            oil_slp,
            mc_load_ratio,
            duty,
            duty_excess,
            dv_duty,
            sustained_load,
            lps,
            psw_drop,
            corroborated_oil_fault,
        )
    ).astype(np.float64, copy=False)
    if not np.all(np.isfinite(out)):
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return out


def _is_corroborated_physical_fault_ood(
    x_raw: np.ndarray,
    oil_temp_excess: float,
) -> bool:
    """Distinguish corroborated physical-fault OOD from benign ambient or single-switch drift.

    Returns True when an out-of-distribution window breaches multi-channel or primary
    pneumatic/lubrication safety invariants (e.g., unseen oil leak where oil_level_low
    co-occurs with pressure_switch drop or thermal rise, LPS activation, TP3 collapse,
    sustained compressor saturation, or DV_pressure spike). Isolated ambient temperature
    drift or an uncorroborated single-switch float drift returns False so MILP hazard
    escalation is suppressed while epistemic OOD abstention and state interval widening
    remain active.
    """
    oil_low = float(x_raw[_FEATURE_INDEX["oil_level_low_ratio"]])
    psw = float(x_raw[_FEATURE_INDEX["pressure_switch_ratio"]])
    lps = float(x_raw[_FEATURE_INDEX["lps_active_ratio"]])
    duty = float(x_raw[_FEATURE_INDEX["comp_duty_ratio"]])
    tp3_min = float(x_raw[_FEATURE_INDEX["tp3_min"]])
    dv = float(x_raw[_FEATURE_INDEX["dv_pressure_mean"]])
    oil_slp = float(x_raw[_FEATURE_INDEX["oil_temp_slope_per_hr"]])

    corroborated_oil = oil_low > 0.30 and (
        psw < 0.70
        or oil_temp_excess > 4.0
        or oil_slp > 1.5
        or lps > 0.05
        or duty > 0.50
    )
    return bool(
        corroborated_oil
        or lps > 0.10
        or tp3_min < 7.2
        or duty > 0.75
        or dv > 0.80
    )


def window_to_features(w: TelemetryFeatureWindow) -> np.ndarray:
    """Extract a deterministic 1D float64 feature vector from a telemetry window."""
    arr = np.array(
        [
            w.tp2_mean,
            w.tp2_std,
            w.tp3_mean,
            w.tp3_min,
            w.h1_mean,
            w.dv_pressure_mean,
            w.dv_pressure_max,
            w.reservoirs_mean,
            w.oil_temp_mean,
            w.oil_temp_max,
            w.oil_temp_slope_per_hr,
            w.motor_current_mean,
            w.motor_current_max,
            w.motor_current_std,
            w.comp_duty_ratio,
            w.dv_electric_duty_ratio,
            w.lps_active_ratio,
            w.oil_level_low_ratio,
            w.pressure_switch_ratio,
        ],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def _extract_failure_interval(
    interval: Any,
) -> tuple[datetime, datetime | None, str | None]:
    """Parse a FailureInterval object or dict into ``(start_time, end_time, asset_id)``."""
    if isinstance(interval, dict):
        raw_start = interval.get("start_time", interval.get("start"))
        raw_end = interval.get("end_time", interval.get("end"))
        asset_id = interval.get("asset_id")
    else:
        raw_start = getattr(interval, "start_time", getattr(interval, "start", None))
        raw_end = getattr(interval, "end_time", getattr(interval, "end", None))
        asset_id = getattr(interval, "asset_id", None)

    if raw_start is None:
        raise ValueError(f"Failure interval missing start_time: {interval!r}")

    start_dt = parse_iso(raw_start)
    end_dt = parse_iso(raw_end) if raw_end is not None else None
    return start_dt, end_dt, asset_id


def _is_hazard_within_horizon(
    t_end: datetime,
    t_horizon: datetime,
    asset_id: str,
    parsed_intervals: list[tuple[datetime, datetime | None, str | None]],
) -> int:
    """Return 1 if any matching failure starts in ``(t_end, t_horizon]`` or is active at ``t_end``."""
    for f_start, f_end, f_asset in parsed_intervals:
        if f_asset is not None and f_asset != asset_id:
            continue
        starts_in_horizon = t_end < f_start <= t_horizon
        active_at_end = f_start <= t_end and (f_end is None or t_end <= f_end)
        if starts_in_horizon or active_at_end:
            return 1
    return 0


def build_supervised_dataset(
    windows: list[TelemetryFeatureWindow],
    failure_intervals: list[Any],
    horizon_hours: float = 12.0,
    tolerance_hours: float | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Build strictly causal ``(X, targets)`` pairs for world-model training/evaluation.

    For each window ``i``, locates the strictly future window ``j`` (same ``asset_id``,
    ``window_end_j > window_end_i``) closest to ``window_end_i + horizon_hours`` within
    ``tolerance_hours`` (defaults to ``0.5 * horizon_hours``). Sets regression targets
    ``oil_temp_next`` and ``tp3_min_next`` from window ``j``, and binary ``hazard_y = 1``
    when any failure interval starts in ``(window_end_i, window_end_i + horizon_hours]``
    or is active at ``window_end_i``.

    Output rows are ordered strictly chronologically by ``window_end``.
    """
    if horizon_hours <= 0.0:
        raise ValueError(f"horizon_hours must be positive, got {horizon_hours}")

    tol_seconds = (
        float(tolerance_hours) * 3600.0
        if tolerance_hours is not None
        else max(60.0, 0.5 * float(horizon_hours) * 3600.0)
    )
    horizon_delta = timedelta(hours=float(horizon_hours))
    horizon_seconds = float(horizon_hours) * 3600.0

    parsed_intervals = [_extract_failure_interval(fi) for fi in failure_intervals]

    by_asset: dict[str, list[tuple[float, datetime, int, TelemetryFeatureWindow]]] = defaultdict(list)
    for orig_idx, w in enumerate(windows):
        dt_end = parse_iso(w.window_end)
        by_asset[w.asset_id].append((dt_end.timestamp(), dt_end, orig_idx, w))

    has_baselines = any("baseline_oil_temp_mean" in w.extra for w in windows)
    records: list[
        tuple[float, str, int, np.ndarray, float, float, int, np.ndarray | None]
    ] = []
    for asset_id, entries in by_asset.items():
        entries.sort(key=lambda item: item[0])
        ts_list = [item[0] for item in entries]
        n_entries = len(entries)

        for i in range(n_entries):
            t_i_sec, t_i_dt, orig_idx, w_i = entries[i]
            target_sec = t_i_sec + horizon_seconds

            pos = bisect.bisect_left(ts_list, target_sec, lo=i + 1)
            best_j: int | None = None
            best_err = float("inf")
            for cand in (pos - 1, pos):
                if i < cand < n_entries:
                    err = abs(ts_list[cand] - target_sec)
                    if err <= tol_seconds and err < best_err:
                        best_err = err
                        best_j = cand

            if best_j is None:
                continue

            w_j = entries[best_j][3]
            hazard_y = _is_hazard_within_horizon(
                t_i_dt, t_i_dt + horizon_delta, asset_id, parsed_intervals
            )
            base_vec: np.ndarray | None = None
            if has_baselines:
                if "baseline_oil_temp_mean" in w_i.extra:
                    base_vec = np.array(
                        [
                            float(w_i.extra["baseline_oil_temp_mean"]),
                            float(w_i.extra.get("baseline_oil_temp_max", w_i.oil_temp_max)),
                            float(w_i.extra.get("baseline_comp_duty_ratio", w_i.comp_duty_ratio)),
                        ],
                        dtype=np.float64,
                    )
                else:
                    base_vec = np.array([np.nan, np.nan, np.nan], dtype=np.float64)
            records.append(
                (
                    t_i_sec,
                    asset_id,
                    orig_idx,
                    window_to_features(w_i),
                    float(w_j.oil_temp_mean),
                    float(w_j.tp3_min),
                    hazard_y,
                    base_vec,
                )
            )

    if not records:
        empty_x = np.empty((0, len(FEATURE_NAMES)), dtype=np.float64)
        empty_targets: dict[str, np.ndarray] = {
            "oil_temp_next": np.empty((0,), dtype=np.float64),
            "tp3_min_next": np.empty((0,), dtype=np.float64),
            "hazard_y": np.empty((0,), dtype=np.int64),
            "valid_indices": np.empty((0,), dtype=np.int64),
        }
        if has_baselines:
            empty_targets["baseline_context"] = np.empty((0, 3), dtype=np.float64)
        return empty_x, empty_targets

    records.sort(key=lambda r: (r[0], r[1]))
    X = np.vstack([r[3] for r in records]).astype(np.float64, copy=False)
    targets: dict[str, np.ndarray] = {
        "oil_temp_next": np.array([r[4] for r in records], dtype=np.float64),
        "tp3_min_next": np.array([r[5] for r in records], dtype=np.float64),
        "hazard_y": np.array([r[6] for r in records], dtype=np.int64),
        "valid_indices": np.array([r[2] for r in records], dtype=np.int64),
    }
    if has_baselines:
        targets["baseline_context"] = np.vstack(
            [r[7] for r in records if r[7] is not None]
        ).astype(np.float64, copy=False)
    return X, targets


def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample split conformal quantile ``ceil((n + 1)(1 - alpha)) / n``."""
    arr = np.asarray(scores, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return 0.0
    level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n))
    return float(np.quantile(arr, level, method="higher"))


def _compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact AUROC via average-rank Mann-Whitney U (zero sklearn dependency)."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    pos_mask = y == 1
    n_pos = int(np.sum(pos_mask))
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = rankdata(s)
    pos_rank_sum = float(np.sum(ranks[pos_mask]))
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


class ConformalWorldModel:
    """Compact LightGBM world model with split-conformal bands & Mahalanobis OOD abstention."""

    def __init__(
        self,
        alpha: float = 0.10,
        horizon_hours: float = 12.0,
        ood_quantile: float = 0.99,
        ood_reg: float = 1e-3,
        n_estimators: int = 60,
        max_depth: int = 4,
        num_leaves: int = 15,
        learning_rate: float = 0.08,
        random_state: int = 42,
    ) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        self.alpha = float(alpha)
        self.horizon_hours = float(horizon_hours)
        self.ood_quantile = float(ood_quantile)
        self.ood_reg = float(ood_reg)
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.num_leaves = int(num_leaves)
        self.learning_rate = float(learning_rate)
        self.random_state = int(random_state)

        self._oil_temp_booster: lgb.Booster | None = None
        self._tp3_min_booster: lgb.Booster | None = None
        self._hazard_booster: lgb.Booster | None = None
        self._hazard_constant_prob: float | None = None

        self.q_oil_temp: float = 0.0
        self.q_tp3_min: float = 0.0
        self.q_hazard: float = 0.0

        self.ood_mean: np.ndarray = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
        self.ood_inv_cov: np.ndarray = np.eye(len(FEATURE_NAMES), dtype=np.float64)
        self.ood_threshold: float = 1.0
        self.ref_baselines: np.ndarray = np.array([60.0, 66.0, 0.10], dtype=np.float64)
        self._uses_comparative_hazard: bool = True
        self._is_fitted: bool = False

    def _require_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError("ConformalWorldModel must be fitted before inference or saving.")

    def _train_regressor(self, X: np.ndarray, y: np.ndarray) -> lgb.Booster:
        min_data = max(1, min(20, len(X) // 5))
        params: dict[str, Any] = {
            "objective": "regression",
            "metric": "l2",
            "max_depth": self.max_depth,
            "num_leaves": self.num_leaves,
            "learning_rate": self.learning_rate,
            "min_data_in_leaf": min_data,
            "verbose": -1,
            "num_threads": 1,
            "seed": self.random_state,
            "deterministic": True,
            "force_col_wise": True,
        }
        dtrain = lgb.Dataset(
            X,
            label=np.asarray(y, dtype=np.float64),
            feature_name=list(FEATURE_NAMES),
            free_raw_data=False,
        )
        return lgb.train(params, dtrain, num_boost_round=self.n_estimators)

    def _train_classifier(
        self,
        Z_haz: np.ndarray,
        y: np.ndarray,
    ) -> tuple[lgb.Booster | None, float | None]:
        y_bin = np.asarray(y, dtype=np.int64)
        n_pos = int(np.sum(y_bin == 1))
        n_neg = int(len(y_bin) - n_pos)
        if n_pos == 0 or n_neg == 0:
            return None, float(np.mean(y_bin)) if len(y_bin) > 0 else 0.0

        min_data = max(1, min(25, len(Z_haz) // 5))
        params: dict[str, Any] = {
            "objective": "binary",
            "metric": "binary_logloss",
            "max_depth": min(3, self.max_depth),
            "num_leaves": min(7, self.num_leaves),
            "learning_rate": self.learning_rate,
            "min_data_in_leaf": min_data,
            "lambda_l2": 5.0,
            "monotone_constraints": list(_HAZARD_MONOTONE_CONSTRAINTS),
            "verbose": -1,
            "num_threads": 1,
            "seed": self.random_state,
            "deterministic": True,
            "force_col_wise": True,
        }
        dtrain = lgb.Dataset(
            Z_haz,
            label=y_bin,
            feature_name=list(HAZARD_FEATURE_NAMES),
            free_raw_data=False,
        )
        booster = lgb.train(params, dtrain, num_boost_round=self.n_estimators)
        return booster, None

    def _predict_raw(
        self,
        X: np.ndarray,
        baselines: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self._require_fitted()
        assert self._oil_temp_booster is not None
        assert self._tp3_min_booster is not None

        pred_oil = np.asarray(self._oil_temp_booster.predict(X), dtype=np.float64)
        pred_tp3 = np.asarray(self._tp3_min_booster.predict(X), dtype=np.float64)
        if self._hazard_booster is not None:
            haz_in = (
                _to_comparative_hazard_features(X, baselines, self.ref_baselines)
                if self._uses_comparative_hazard
                else X
            )
            pred_haz = np.clip(
                np.asarray(self._hazard_booster.predict(haz_in), dtype=np.float64), 0.0, 1.0
            )
        else:
            const_p = float(self._hazard_constant_prob or 0.0)
            pred_haz = np.full(X.shape[0], const_p, dtype=np.float64)
        return pred_oil, pred_tp3, pred_haz

    def mahalanobis_distance(self, x: np.ndarray) -> float:
        """Compute regularized Mahalanobis distance for a single 1D feature vector."""
        self._require_fitted()
        diff = np.asarray(x, dtype=np.float64) - self.ood_mean
        quad = float(diff @ self.ood_inv_cov @ diff)
        return float(np.sqrt(max(0.0, quad)))

    def _mahalanobis_batch(self, X: np.ndarray) -> np.ndarray:
        diff = X - self.ood_mean
        quad = np.einsum("ij,jk,ik->i", diff, self.ood_inv_cov, diff)
        return np.sqrt(np.maximum(0.0, quad))

    def fit(
        self,
        train_X: np.ndarray,
        train_targets: dict[str, np.ndarray],
        cal_X: np.ndarray | None = None,
        cal_targets: dict[str, np.ndarray] | None = None,
        *,
        cal_fraction: float = 0.25,
        cal_healthy_mask: np.ndarray | None = None,
    ) -> ConformalWorldModel:
        """Fit LightGBM boosters, split-conformal quantiles, and Mahalanobis OOD detector.

        If ``cal_X`` and ``cal_targets`` are omitted, performs a strictly chronological
        split reserving the final ``cal_fraction`` of samples for calibration.
        """
        X_tr = np.asarray(train_X, dtype=np.float64)
        if X_tr.ndim != 2 or X_tr.shape[1] != len(FEATURE_NAMES):
            raise ValueError(
                f"Expected feature matrix of shape (n, {len(FEATURE_NAMES)}), got {X_tr.shape}"
            )
        if len(X_tr) < 4:
            raise ValueError(f"Need at least 4 training samples, got {len(X_tr)}")

        if cal_X is None or cal_targets is None:
            split_idx = max(2, int(len(X_tr) * (1.0 - cal_fraction)))
            if split_idx >= len(X_tr):
                split_idx = len(X_tr) - 1
            X_cal = X_tr[split_idx:]
            t_cal = {k: np.asarray(v)[split_idx:] for k, v in train_targets.items()}
            X_fit = X_tr[:split_idx]
            t_fit = {k: np.asarray(v)[:split_idx] for k, v in train_targets.items()}
        else:
            X_fit = X_tr
            t_fit = {k: np.asarray(v) for k, v in train_targets.items()}
            X_cal = np.asarray(cal_X, dtype=np.float64)
            t_cal = {k: np.asarray(v) for k, v in cal_targets.items()}

        if X_cal.ndim != 2 or X_cal.shape[1] != len(FEATURE_NAMES) or len(X_cal) == 0:
            raise ValueError(f"Invalid calibration feature matrix shape: {X_cal.shape}")

        y_fit_haz = np.asarray(t_fit["hazard_y"], dtype=np.int64)
        healthy_fit_mask = y_fit_haz == 0
        ref_rows = X_fit[healthy_fit_mask] if np.any(healthy_fit_mask) else X_fit
        self.ref_baselines = np.array(
            [
                float(np.median(ref_rows[:, _FEATURE_INDEX["oil_temp_mean"]])),
                float(np.median(ref_rows[:, _FEATURE_INDEX["oil_temp_max"]])),
                float(np.median(ref_rows[:, _FEATURE_INDEX["comp_duty_ratio"]])),
            ],
            dtype=np.float64,
        )
        self._uses_comparative_hazard = True

        fit_baselines = t_fit.get("baseline_context")
        cal_baselines = t_cal.get("baseline_context")
        Z_fit_haz = _to_comparative_hazard_features(X_fit, fit_baselines, self.ref_baselines)

        self._oil_temp_booster = self._train_regressor(X_fit, t_fit["oil_temp_next"])
        self._tp3_min_booster = self._train_regressor(X_fit, t_fit["tp3_min_next"])
        self._hazard_booster, self._hazard_constant_prob = self._train_classifier(
            Z_fit_haz, y_fit_haz
        )
        self._is_fitted = True

        # Split conformal calibration on chronological calibration set
        pred_oil_cal, pred_tp3_cal, pred_haz_cal = self._predict_raw(X_cal, cal_baselines)
        oil_scores = np.abs(np.asarray(t_cal["oil_temp_next"], dtype=np.float64) - pred_oil_cal)
        tp3_scores = np.abs(np.asarray(t_cal["tp3_min_next"], dtype=np.float64) - pred_tp3_cal)
        self.q_oil_temp = _conformal_quantile(oil_scores, self.alpha)
        self.q_tp3_min = _conformal_quantile(tp3_scores, self.alpha)

        y_cal_haz = np.asarray(t_cal["hazard_y"], dtype=np.int64)
        haz_scores = np.abs(y_cal_haz.astype(np.float64) - pred_haz_cal)
        self.q_hazard = _conformal_quantile(haz_scores, self.alpha)

        # Fit regularized Mahalanobis OOD detector on healthy calibration windows
        if cal_healthy_mask is not None:
            healthy_mask = np.asarray(cal_healthy_mask, dtype=bool)
            X_healthy = X_cal[healthy_mask]
        else:
            X_healthy = X_cal[y_cal_haz == 0]

        if len(X_healthy) < 2:
            X_healthy = X_cal

        d = X_healthy.shape[1]
        self.ood_mean = np.mean(X_healthy, axis=0)
        centered = X_healthy - self.ood_mean
        denom = max(1, len(X_healthy) - 1)
        cov = (centered.T @ centered) / float(denom)
        reg_cov = cov + self.ood_reg * np.eye(d, dtype=np.float64)
        self.ood_inv_cov = np.linalg.inv(reg_cov)

        healthy_dists = self._mahalanobis_batch(X_healthy)
        self.ood_threshold = max(1e-6, float(np.quantile(healthy_dists, self.ood_quantile)))
        return self

    def _build_derated_features(self, x_base: np.ndarray) -> np.ndarray:
        """Apply ~30% load-derating perturbation to a base feature vector."""
        x_d = x_base.copy()
        x_d[_FEATURE_INDEX["comp_duty_ratio"]] *= 0.70
        x_d[_FEATURE_INDEX["dv_electric_duty_ratio"]] *= 0.70
        x_d[_FEATURE_INDEX["motor_current_mean"]] *= 0.75
        x_d[_FEATURE_INDEX["motor_current_max"]] *= 0.78
        x_d[_FEATURE_INDEX["motor_current_std"]] *= 0.75
        if x_d[_FEATURE_INDEX["oil_temp_slope_per_hr"]] > 0.0:
            x_d[_FEATURE_INDEX["oil_temp_slope_per_hr"]] *= 0.70
        x_d[_FEATURE_INDEX["dv_pressure_mean"]] *= 0.85
        x_d[_FEATURE_INDEX["dv_pressure_max"]] *= 0.85
        return x_d

    def predict_counterfactuals(
        self,
        window: TelemetryFeatureWindow,
        horizon_hours: float = 12.0,
        unplanned_outage_cost_usd: float = 18500.0,
        risk_aversion_lambda: float = 0.5,
    ) -> WorldForecast:
        """Evaluate all 4 counterfactual actions with conformal intervals and OOD abstention."""
        self._require_fitted()
        t0 = time.perf_counter()

        x_base = window_to_features(window)
        x_derated = self._build_derated_features(x_base)
        x_batch = np.vstack((x_base, x_derated))
        base_vec = _extract_window_baseline(window, self.ref_baselines)
        base_batch = np.vstack((base_vec, base_vec))

        pred_oil_arr, pred_tp3_arr, pred_haz_arr = self._predict_raw(x_batch, base_batch)

        ood_dist = self.mahalanobis_distance(x_base)
        is_ood = ood_dist > self.ood_threshold
        sensor_unhealthy = not window.sensor_health_ok
        oil_temp_excess = float(x_base[_FEATURE_INDEX["oil_temp_mean"]] - base_vec[0])
        is_physical_fault_ood = is_ood and _is_corroborated_physical_fault_ood(
            x_base, oil_temp_excess
        )

        scale = 1.0
        reasons: list[str] = []
        if is_ood:
            scale = min(3.0, ood_dist / max(self.ood_threshold, 1e-6))
            if is_physical_fault_ood:
                reasons.append(
                    f"OOD regime detected (Mahalanobis={ood_dist:.2f} > {self.ood_threshold:.2f}; "
                    f"corroborated physical fault)"
                )
            else:
                reasons.append(
                    f"OOD regime detected (Mahalanobis={ood_dist:.2f} > {self.ood_threshold:.2f}; "
                    f"benign regime/sensor shift — MILP hazard escalation suppressed)"
                )
        if sensor_unhealthy:
            scale = max(scale, 1.5)
            reasons.append(
                f"Unhealthy sensors detected: {window.stuck_sensors} / "
                f"packet_gap={window.packet_gap_ratio:.2f}"
            )

        abstain_recommended = bool(reasons)
        abstain_reason = "; ".join(reasons) if reasons else None

        horizon_ratio = max(0.1, float(horizon_hours) / max(self.horizon_hours, 1e-6))

        # 1) Base forecast: continue_operation
        base_oil = float(pred_oil_arr[0])
        base_tp3 = float(pred_tp3_arr[0])
        base_haz = float(np.clip(pred_haz_arr[0], 0.0, 1.0))

        if abs(horizon_ratio - 1.0) > 1e-9:
            base_oil = float(
                window.oil_temp_mean + (base_oil - window.oil_temp_mean) * horizon_ratio
            )
            base_haz = float(np.clip(1.0 - (1.0 - base_haz) ** horizon_ratio, 0.0, 1.0))

        w_oil = self.q_oil_temp * scale
        w_tp3 = self.q_tp3_min * scale
        # Calibrated Bernoulli-Wilson probability uncertainty band; factorize epistemic
        # OOD so benign seasonal/isolated-sensor drift abstains and widens state bands
        # without falsely multiplying MILP outage hazard into costly false stops.
        haz_scale = scale if is_physical_fault_ood else 1.0
        wilson_hw = 1.645 * float(np.sqrt(max(base_haz * (1.0 - base_haz), 1e-4) / 40.0))
        w_haz = min(self.q_hazard, wilson_hw + 0.015) * haz_scale

        def _make_option(
            action: InterventionAction,
            oil: float,
            oil_hw: float,
            tp3: float,
            tp3_hw: float,
            haz: float,
            haz_hw: float,
            planned_cost: float,
        ) -> CounterfactualOption:
            haz_c = float(np.clip(haz, 0.0, 1.0))
            haz_lo = max(0.0, haz_c - haz_hw)
            haz_hi = min(1.0, haz_c + haz_hw)
            tp3_lo = min(tp3, max(0.0, tp3 - tp3_hw))
            tp3_hi = tp3 + tp3_hw
            expected_cost = float(planned_cost + haz_c * unplanned_outage_cost_usd)
            risk_adj_cost = float(
                expected_cost
                + risk_aversion_lambda * max(0.0, haz_hi - haz_c) * unplanned_outage_cost_usd
            )
            return CounterfactualOption(
                action=action,
                horizon_hours=float(horizon_hours),
                predicted_oil_temp=float(oil),
                oil_temp_interval=(float(oil - oil_hw), float(oil + oil_hw)),
                predicted_tp3_min=float(tp3),
                tp3_interval=(float(tp3_lo), float(tp3_hi)),
                hazard_prob=haz_c,
                hazard_interval=(float(haz_lo), float(haz_hi)),
                expected_cost_usd=expected_cost,
                risk_adjusted_cost_usd=risk_adj_cost,
            )

        opt_continue = _make_option(
            action=InterventionAction.CONTINUE_OPERATION,
            oil=base_oil,
            oil_hw=w_oil,
            tp3=base_tp3,
            tp3_hw=w_tp3,
            haz=base_haz,
            haz_hw=w_haz,
            planned_cost=0.0,
        )

        # 2) derate_load_30pct: ~25-30% lower thermal/pressure stress, moderate hazard reduction
        model_derate_haz = float(np.clip(pred_haz_arr[1], 0.0, 1.0))
        if abs(horizon_ratio - 1.0) > 1e-9:
            model_derate_haz = float(
                np.clip(1.0 - (1.0 - model_derate_haz) ** horizon_ratio, 0.0, 1.0)
            )
        excess_oil = max(0.0, base_oil - _AMBIENT_OIL_TEMP_C)
        oil_rise = max(0.0, base_oil - window.oil_temp_mean)
        derate_oil = base_oil - 0.28 * oil_rise - 0.08 * excess_oil
        derate_tp3 = base_tp3 + 0.25 * max(0.0, _NOMINAL_TP3_BAR - base_tp3)
        derate_haz = float(
            np.clip(
                0.5 * model_derate_haz + 0.5 * (0.65 * base_haz),
                0.50 * base_haz,
                0.75 * base_haz,
            )
        )
        opt_derate = _make_option(
            action=InterventionAction.DERATE_LOAD_30PCT,
            oil=derate_oil,
            oil_hw=w_oil * 1.05,
            tp3=derate_tp3,
            tp3_hw=w_tp3 * 1.05,
            haz=derate_haz,
            haz_hw=w_haz * 0.85,
            planned_cost=_DERATE_COST_12H_USD * horizon_ratio,
        )

        # 3) switch_redundant_unit: isolates primary onto standby APU
        switch_oil = _AMBIENT_OIL_TEMP_C + 0.55 * max(0.0, base_oil - _AMBIENT_OIL_TEMP_C)
        switch_tp3 = max(base_tp3, 0.96 * _NOMINAL_TP3_BAR)
        switch_haz = min(0.03, 0.08 * base_haz)
        opt_switch = _make_option(
            action=InterventionAction.SWITCH_REDUNDANT_UNIT,
            oil=switch_oil,
            oil_hw=w_oil * 0.50,
            tp3=switch_tp3,
            tp3_hw=w_tp3 * 0.50,
            haz=switch_haz,
            haz_hw=min(0.05 * haz_scale, w_haz * 0.25),
            planned_cost=_SWITCH_REDUNDANT_COST_USD,
        )

        # 4) scheduled_stop_now: immediate controlled shutdown (zero catastrophic outage hazard)
        stop_oil = _AMBIENT_OIL_TEMP_C + 0.30 * max(0.0, window.oil_temp_mean - _AMBIENT_OIL_TEMP_C)
        stop_tp3 = 0.0
        stop_haz = 0.0
        stop_haz_hw = min(0.02 * max(0.0, haz_scale - 1.0), 0.05)
        opt_stop = _make_option(
            action=InterventionAction.SCHEDULED_STOP_NOW,
            oil=stop_oil,
            oil_hw=w_oil * 0.35,
            tp3=stop_tp3,
            tp3_hw=min(1.0, w_tp3 * 0.25),
            haz=stop_haz,
            haz_hw=stop_haz_hw,
            planned_cost=_SCHEDULED_STOP_COST_USD,
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return WorldForecast(
            asset_id=window.asset_id,
            as_of_valid=window.window_end,
            ood_distance=float(ood_dist),
            ood_threshold=float(self.ood_threshold),
            abstain_recommended=abstain_recommended,
            abstain_reason=abstain_reason,
            horizon_hours=float(horizon_hours),
            counterfactuals=[opt_continue, opt_derate, opt_switch, opt_stop],
            inference_ms=float(elapsed_ms),
        )

    def evaluate_calibration(
        self,
        test_windows: Sequence[TelemetryFeatureWindow] | np.ndarray,
        test_targets: dict[str, np.ndarray],
        *,
        hazard_threshold: float = 0.5,
    ) -> dict[str, float]:
        """Evaluate empirical conformal coverage, hazard metrics, and OOD flagging rate."""
        self._require_fitted()

        if isinstance(test_windows, np.ndarray):
            X_test = np.asarray(test_windows, dtype=np.float64)
            sensor_unhealthy = np.zeros(len(X_test), dtype=bool)
            test_baselines = test_targets.get("baseline_context")
        else:
            if len(test_windows) == 0:
                return {
                    "oil_temp_coverage": 0.0,
                    "tp3_min_coverage": 0.0,
                    "hazard_coverage": 0.0,
                    "hazard_auroc": 0.5,
                    "hazard_brier": 0.0,
                    "hazard_recall": 0.0,
                    "ood_flag_rate": 0.0,
                    "oil_temp_mae": 0.0,
                    "tp3_min_mae": 0.0,
                    "target_coverage": float(1.0 - self.alpha),
                    "n_samples": 0.0,
                }
            X_test = np.vstack([window_to_features(w) for w in test_windows])
            sensor_unhealthy = np.array([not w.sensor_health_ok for w in test_windows], dtype=bool)
            if any("baseline_oil_temp_mean" in w.extra for w in test_windows):
                test_baselines = np.vstack(
                    [_extract_window_baseline(w, self.ref_baselines) for w in test_windows]
                )
            else:
                test_baselines = test_targets.get("baseline_context")

        n = len(X_test)
        if n == 0:
            return {
                "oil_temp_coverage": 0.0,
                "tp3_min_coverage": 0.0,
                "hazard_coverage": 0.0,
                "hazard_auroc": 0.5,
                "hazard_brier": 0.0,
                "hazard_recall": 0.0,
                "ood_flag_rate": 0.0,
                "oil_temp_mae": 0.0,
                "tp3_min_mae": 0.0,
                "target_coverage": float(1.0 - self.alpha),
                "n_samples": 0.0,
            }

        pred_oil, pred_tp3, pred_haz = self._predict_raw(X_test, test_baselines)
        y_oil = np.asarray(test_targets["oil_temp_next"], dtype=np.float64)
        y_tp3 = np.asarray(test_targets["tp3_min_next"], dtype=np.float64)
        y_haz = np.asarray(test_targets["hazard_y"], dtype=np.int64)

        ood_dists = self._mahalanobis_batch(X_test)
        is_ood = ood_dists > self.ood_threshold
        scales = np.ones(n, dtype=np.float64)
        scales = np.where(
            is_ood,
            np.minimum(3.0, ood_dists / max(self.ood_threshold, 1e-6)),
            scales,
        )
        scales = np.where(sensor_unhealthy, np.maximum(scales, 1.5), scales)

        oil_hw = self.q_oil_temp * scales
        tp3_hw = self.q_tp3_min * scales
        haz_hw = self.q_hazard * scales

        oil_covered = (y_oil >= pred_oil - oil_hw) & (y_oil <= pred_oil + oil_hw)
        tp3_lo = np.minimum(pred_tp3, np.maximum(0.0, pred_tp3 - tp3_hw))
        tp3_covered = (y_tp3 >= tp3_lo) & (y_tp3 <= pred_tp3 + tp3_hw)
        haz_lo = np.maximum(0.0, pred_haz - haz_hw)
        haz_hi = np.minimum(1.0, pred_haz + haz_hw)
        haz_covered = (y_haz >= haz_lo) & (y_haz <= haz_hi)

        pos_mask = y_haz == 1
        n_pos = int(np.sum(pos_mask))
        recall = (
            float(np.mean(pred_haz[pos_mask] >= hazard_threshold)) if n_pos > 0 else 0.0
        )

        return {
            "oil_temp_coverage": float(np.mean(oil_covered)),
            "tp3_min_coverage": float(np.mean(tp3_covered)),
            "hazard_coverage": float(np.mean(haz_covered)),
            "hazard_auroc": _compute_auroc(y_haz, pred_haz),
            "hazard_brier": float(np.mean((pred_haz - y_haz.astype(np.float64)) ** 2)),
            "hazard_recall": recall,
            "ood_flag_rate": float(np.mean(is_ood)),
            "oil_temp_mae": float(np.mean(np.abs(y_oil - pred_oil))),
            "tp3_min_mae": float(np.mean(np.abs(y_tp3 - pred_tp3))),
            "target_coverage": float(1.0 - self.alpha),
            "n_samples": float(n),
        }

    def save(self, path: Path | str) -> Path:
        """Persist model safely as UTF-8 JSON using LightGBM text booster serialization."""
        self._require_fitted()
        assert self._oil_temp_booster is not None
        assert self._tp3_min_booster is not None

        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": _SERIALIZATION_FORMAT_VERSION,
            "feature_names": list(FEATURE_NAMES),
            "hazard_feature_names": list(HAZARD_FEATURE_NAMES),
            "uses_comparative_hazard": self._uses_comparative_hazard,
            "ref_baselines": self.ref_baselines.tolist(),
            "alpha": self.alpha,
            "horizon_hours": self.horizon_hours,
            "ood_quantile": self.ood_quantile,
            "ood_reg": self.ood_reg,
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "num_leaves": self.num_leaves,
            "learning_rate": self.learning_rate,
            "random_state": self.random_state,
            "q_oil_temp": self.q_oil_temp,
            "q_tp3_min": self.q_tp3_min,
            "q_hazard": self.q_hazard,
            "ood_mean": self.ood_mean.tolist(),
            "ood_inv_cov": self.ood_inv_cov.tolist(),
            "ood_threshold": self.ood_threshold,
            "oil_temp_model_str": self._oil_temp_booster.model_to_string(),
            "tp3_min_model_str": self._tp3_min_booster.model_to_string(),
            "hazard_model_str": (
                self._hazard_booster.model_to_string()
                if self._hazard_booster is not None
                else None
            ),
            "hazard_constant_prob": self._hazard_constant_prob,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load(cls, path: Path | str) -> ConformalWorldModel:
        """Restore a ``ConformalWorldModel`` from a JSON file created by :meth:`save`."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        saved_features = tuple(raw["feature_names"])
        if saved_features != FEATURE_NAMES:
            raise ValueError(
                f"Feature mismatch in saved model: expected {FEATURE_NAMES}, got {saved_features}"
            )

        model = cls(
            alpha=float(raw["alpha"]),
            horizon_hours=float(raw["horizon_hours"]),
            ood_quantile=float(raw["ood_quantile"]),
            ood_reg=float(raw["ood_reg"]),
            n_estimators=int(raw["n_estimators"]),
            max_depth=int(raw["max_depth"]),
            num_leaves=int(raw["num_leaves"]),
            learning_rate=float(raw["learning_rate"]),
            random_state=int(raw["random_state"]),
        )
        model.q_oil_temp = float(raw["q_oil_temp"])
        model.q_tp3_min = float(raw["q_tp3_min"])
        model.q_hazard = float(raw["q_hazard"])
        model.ood_mean = np.asarray(raw["ood_mean"], dtype=np.float64)
        model.ood_inv_cov = np.asarray(raw["ood_inv_cov"], dtype=np.float64)
        model.ood_threshold = float(raw["ood_threshold"])
        model._uses_comparative_hazard = bool(raw.get("uses_comparative_hazard", False))
        if "ref_baselines" in raw:
            model.ref_baselines = np.asarray(raw["ref_baselines"], dtype=np.float64)
        model._oil_temp_booster = lgb.Booster(model_str=raw["oil_temp_model_str"])
        model._tp3_min_booster = lgb.Booster(model_str=raw["tp3_min_model_str"])
        if raw["hazard_model_str"] is not None:
            model._hazard_booster = lgb.Booster(model_str=raw["hazard_model_str"])
            model._hazard_constant_prob = None
        else:
            model._hazard_booster = None
            model._hazard_constant_prob = (
                float(raw["hazard_constant_prob"])
                if raw["hazard_constant_prob"] is not None
                else 0.0
            )
        model._is_fitted = True
        return model


__all__ = [
    "FEATURE_NAMES",
    "HAZARD_FEATURE_NAMES",
    "window_to_features",
    "build_supervised_dataset",
    "ConformalWorldModel",
]
