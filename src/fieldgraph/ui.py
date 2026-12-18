"""Zero-build offline Ops Inspector Web UI & HTTP server for fieldgraph.

Serves a single-file high-contrast engineering console over Python stdlib
``http.server.ThreadingHTTPServer`` with zero CDN or external network
dependencies (100% air-gapped capable).
"""

from __future__ import annotations

import inspect
import json
import math
import re
import time
from datetime import datetime
from enum import Enum
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from pydantic import BaseModel

from fieldgraph import __version__
from fieldgraph.types import (
    ActionProposal,
    ActionStatus,
    CounterfactualOption,
    DispatchAllocation,
    DispatchPlan,
    InterventionAction,
    ObjectType,
    OntologyObject,
    StaleVersionError,
    TelemetryFeatureWindow,
    TimeSlot,
    WorldForecast,
    to_iso,
    utc_now,
)

__all__ = [
    "OpsInspectorApp",
    "create_inspector_server",
    "render_inspector_html",
]


def _normalize_iso_qs(val: str | None) -> str | None:
    """Restore unencoded '+' timezone offsets converted to space by URL query decoding."""
    if val is None:
        return None
    return re.sub(r" (\d{2}:\d{2})$", r"+\1", val.strip())


def _to_jsonable(obj: Any) -> Any:
    """Recursively convert Pydantic models, enums, datetimes, and numpy scalars to JSON types."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, datetime):
        return to_iso(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_jsonable(v) for v in obj]
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return obj.item()
        except Exception:
            pass
    if hasattr(obj, "__dict__"):
        return {k: _to_jsonable(v) for k, v in vars(obj).items() if not k.startswith("_")}
    return str(obj)


def _call_with_supported_kwargs(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Call ``fn`` passing only keyword arguments present in its signature (or all if ``**kwargs``)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(*args, **kwargs)
    params = sig.parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if accepts_var_kw:
        return fn(*args, **kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in params and v is not None}
    return fn(*args, **filtered)


def _default_telemetry_window(asset_id: str, props: dict[str, Any] | None = None) -> TelemetryFeatureWindow:
    """Build a realistic MetroPT APU telemetry feature window when no demo window is provided."""
    props = props or {}
    now = utc_now()
    oil_temp = float(props.get("oil_temp_c", props.get("oil_temp_mean", 76.4)))
    tp3 = float(props.get("tp3_bar", props.get("tp3_mean", 8.15)))
    motor_curr = float(props.get("motor_current_a", props.get("motor_current_mean", 5.85)))
    return TelemetryFeatureWindow(
        asset_id=asset_id,
        dataset="metropt3",
        window_start=to_iso(now),
        window_end=to_iso(now),
        sample_count=360,
        tp2_mean=8.42,
        tp2_std=0.61,
        tp3_mean=tp3,
        tp3_min=max(5.2, tp3 - 0.85),
        h1_mean=7.95,
        dv_pressure_mean=0.28,
        dv_pressure_max=1.15,
        reservoirs_mean=8.12,
        oil_temp_mean=oil_temp,
        oil_temp_max=oil_temp + 3.8,
        oil_temp_slope_per_hr=1.45,
        motor_current_mean=motor_curr,
        motor_current_max=motor_curr + 1.4,
        motor_current_std=0.48,
        comp_duty_ratio=0.74,
        dv_electric_duty_ratio=0.22,
        lps_active_ratio=0.06,
        oil_level_low_ratio=0.08,
        pressure_switch_ratio=0.91,
        stuck_sensors=[],
        packet_gap_ratio=0.0,
        startup_transient=False,
        in_planned_outage=False,
        sensor_health_ok=True,
        anomaly_score=0.62,
    )


def _analytical_world_forecast(window: TelemetryFeatureWindow, horizon_hours: float = 12.0) -> WorldForecast:
    """Fast analytical Conformal World Model fallback (< 0.5 ms) when no trained model is injected."""
    t0 = time.perf_counter()

    # Deterministic stress score from MetroPT physical indicators
    temp_stress = max(0.0, (window.oil_temp_mean - 62.0) / 22.0)
    slope_stress = max(0.0, window.oil_temp_slope_per_hr / 2.5)
    pressure_stress = max(0.0, (8.6 - window.tp3_min) / 2.6)
    duty_stress = max(0.0, (window.comp_duty_ratio - 0.45) / 0.55)
    lps_stress = min(1.0, window.lps_active_ratio * 2.5 + window.oil_level_low_ratio * 1.8)

    raw_logit = -1.65 + 1.15 * temp_stress + 0.85 * slope_stress + 0.95 * pressure_stress + 0.70 * duty_stress + 0.90 * lps_stress
    base_hazard = 1.0 / (1.0 + math.exp(-raw_logit))
    base_hazard = max(0.05, min(0.92, base_hazard))

    # OOD Mahalanobis-like proxy distance
    ood_distance = round(
        math.sqrt(
            ((window.oil_temp_mean - 64.0) / 14.0) ** 2
            + ((window.tp3_mean - 8.7) / 1.1) ** 2
            + ((window.motor_current_mean - 4.8) / 1.8) ** 2
            + (len(window.stuck_sensors) * 2.4) ** 2
            + (window.packet_gap_ratio * 6.0) ** 2
        ),
        3,
    )
    ood_threshold = 3.5
    abstain_recommended = (
        ood_distance > ood_threshold
        or not window.sensor_health_ok
        or len(window.stuck_sensors) > 0
        or window.packet_gap_ratio > 0.25
    )
    abstain_reason: str | None = None
    if abstain_recommended:
        reasons = []
        if ood_distance > ood_threshold:
            reasons.append(f"OOD distance {ood_distance:.2f} > {ood_threshold:.2f}")
        if window.stuck_sensors:
            reasons.append(f"stuck sensors: {', '.join(window.stuck_sensors)}")
        if window.packet_gap_ratio > 0.25:
            reasons.append(f"packet gap {window.packet_gap_ratio:.0%}")
        if not window.sensor_health_ok and not reasons:
            reasons.append("sensor health check failed")
        abstain_reason = "; ".join(reasons)

    # Conformal half-widths widen slightly with OOD distance
    q_hazard = min(0.18, 0.065 + 0.018 * ood_distance)
    q_temp = 2.6 + 0.55 * ood_distance
    q_tp3 = 0.24 + 0.06 * ood_distance
    outage_cost_usd = 18_500.0
    risk_lambda = 0.5

    specs = [
        (InterventionAction.CONTINUE_OPERATION, 1.00, 0.0, 1.0, 0.0),
        (InterventionAction.DERATE_LOAD_30PCT, 0.42, 950.0, 0.55, 0.35),
        (InterventionAction.SWITCH_REDUNDANT_UNIT, 0.22, 1_550.0, 0.30, 0.55),
        (InterventionAction.SCHEDULED_STOP_NOW, 0.08, 2_350.0, 0.12, 0.70),
    ]

    counterfactuals: list[CounterfactualOption] = []
    for action, hazard_mult, direct_cost, temp_mult, tp3_recov in specs:
        h = max(0.01, min(0.96, base_hazard * hazard_mult))
        h_lo = round(max(0.0, h - q_hazard), 4)
        h_hi = round(min(1.0, h + q_hazard), 4)
        pred_temp = round(window.oil_temp_mean + max(0.0, window.oil_temp_slope_per_hr) * (horizon_hours * 0.35) * temp_mult - (1.0 - temp_mult) * 6.5, 2)
        pred_tp3 = round(min(9.6, window.tp3_min + tp3_recov), 2)
        expected_cost = round(direct_cost + h * outage_cost_usd, 2)
        risk_adj_cost = round(direct_cost + ((1.0 - risk_lambda) * h + risk_lambda * h_hi) * outage_cost_usd, 2)
        counterfactuals.append(
            CounterfactualOption(
                action=action,
                horizon_hours=horizon_hours,
                predicted_oil_temp=pred_temp,
                oil_temp_interval=(round(pred_temp - q_temp, 2), round(pred_temp + q_temp, 2)),
                predicted_tp3_min=pred_tp3,
                tp3_interval=(round(max(0.0, pred_tp3 - q_tp3), 2), round(pred_tp3 + q_tp3, 2)),
                hazard_prob=round(h, 4),
                hazard_interval=(h_lo, h_hi),
                expected_cost_usd=expected_cost,
                risk_adjusted_cost_usd=risk_adj_cost,
            )
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return WorldForecast(
        asset_id=window.asset_id,
        as_of_valid=window.window_end,
        ood_distance=ood_distance,
        ood_threshold=ood_threshold,
        abstain_recommended=abstain_recommended,
        abstain_reason=abstain_reason,
        horizon_hours=horizon_hours,
        counterfactuals=counterfactuals,
        inference_ms=elapsed_ms,
    )


def _solve_single_asset_milp(
    forecast: WorldForecast,
    risk_lambda: float = 0.5,
    outage_cost_usd: float = 18_500.0,
) -> tuple[DispatchPlan, list[dict[str, Any]]]:
    """Solve single-asset Stop Now vs Shift Change vs Next Planned Window vs Defer via HiGHS MILP."""
    try:
        import numpy as np
        from scipy.optimize import Bounds, LinearConstraint, milp

        has_highs = True
    except Exception:
        has_highs = False

    t0 = time.perf_counter()

    cf_by_action = {cf.action: cf for cf in forecast.counterfactuals}
    default_cf = (
        forecast.counterfactuals[0]
        if forecast.counterfactuals
        else CounterfactualOption(
            action=InterventionAction.CONTINUE_OPERATION,
            horizon_hours=forecast.horizon_hours,
            predicted_oil_temp=72.0,
            oil_temp_interval=(69.0, 75.0),
            predicted_tp3_min=8.0,
            tp3_interval=(7.7, 8.3),
            hazard_prob=0.25,
            hazard_interval=(0.18, 0.34),
            expected_cost_usd=4625.0,
            risk_adjusted_cost_usd=5457.5,
        )
    )

    slot_specs = [
        (
            "Stop Now",
            TimeSlot.NOW,
            InterventionAction.SCHEDULED_STOP_NOW,
            2_350.0,
            2,
            {"seal_kit_apu": 1},
            0.18,
        ),
        (
            "Shift Change",
            TimeSlot.SHIFT_CHANGE,
            InterventionAction.DERATE_LOAD_30PCT,
            1_150.0,
            1,
            {"seal_kit_apu": 1},
            0.52,
        ),
        (
            "Next Planned Window",
            TimeSlot.NEXT_PLANNED_WINDOW,
            InterventionAction.SWITCH_REDUNDANT_UNIT,
            1_650.0,
            1,
            {"seal_kit_apu": 1},
            0.38,
        ),
        (
            "Defer",
            TimeSlot.DEFER,
            InterventionAction.CONTINUE_OPERATION,
            0.0,
            0,
            {},
            1.00,
        ),
    ]

    candidates: list[dict[str, Any]] = []
    for label, slot, action, planned_cost, crew_req, parts_req, fallback_mult in slot_specs:
        cf = cf_by_action.get(action)
        if cf is not None:
            h_prob = float(cf.hazard_prob)
            h_lo, h_hi = float(cf.hazard_interval[0]), float(cf.hazard_interval[1])
        else:
            h_prob = max(0.01, min(0.95, float(default_cf.hazard_prob) * fallback_mult))
            h_lo = max(0.0, h_prob - 0.08)
            h_hi = min(1.0, h_prob + 0.08)

        expected_risk = round(h_prob * outage_cost_usd, 2)
        risk_adj_risk = round(((1.0 - risk_lambda) * h_prob + risk_lambda * h_hi) * outage_cost_usd, 2)
        total_risk_adj = round(planned_cost + risk_adj_risk, 2)
        candidates.append(
            {
                "label": label,
                "time_slot": slot,
                "action": action,
                "crew_required": crew_req,
                "parts_required": parts_req,
                "planned_cost_usd": round(planned_cost, 2),
                "expected_outage_risk_usd": expected_risk,
                "total_risk_adjusted_cost_usd": total_risk_adj,
                "hazard_prob": round(h_prob, 4),
                "hazard_lower_bound": round(h_lo, 4),
                "hazard_upper_bound": round(h_hi, 4),
            }
        )

    # Solve binary MILP via scipy.optimize.milp (HiGHS)
    solver_status = "OPTIMAL"
    best_idx = 0
    if has_highs:
        try:
            c = np.array([item["total_risk_adjusted_cost_usd"] for item in candidates], dtype=float)
            # Exactly one option selected + crew budget <= 3
            a_eq = np.ones((1, len(candidates)), dtype=float)
            a_crew = np.array([[item["crew_required"] for item in candidates]], dtype=float)
            constraints = [
                LinearConstraint(a_eq, lb=[1.0], ub=[1.0]),
                LinearConstraint(a_crew, lb=[0.0], ub=[3.0]),
            ]
            integrality = np.ones(len(candidates), dtype=int)
            bounds = Bounds(lb=np.zeros(len(candidates)), ub=np.ones(len(candidates)))
            res = milp(c=c, integrality=integrality, bounds=bounds, constraints=constraints)
            if res.success and res.x is not None:
                best_idx = int(np.argmax(res.x))
                solver_status = "OPTIMAL_HIGHS"
            else:
                best_idx = min(range(len(candidates)), key=lambda i: candidates[i]["total_risk_adjusted_cost_usd"])
                solver_status = "FALLBACK_MIN"
        except Exception:
            best_idx = min(range(len(candidates)), key=lambda i: candidates[i]["total_risk_adjusted_cost_usd"])
            solver_status = "FALLBACK_MIN"
    else:
        best_idx = min(range(len(candidates)), key=lambda i: candidates[i]["total_risk_adjusted_cost_usd"])
        solver_status = "FALLBACK_MIN"

    solve_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    chosen = candidates[best_idx]
    defer_cost = next(
        (item["total_risk_adjusted_cost_usd"] for item in candidates if item["time_slot"] == TimeSlot.DEFER),
        chosen["total_risk_adjusted_cost_usd"],
    )
    savings = round(max(0.0, defer_cost - chosen["total_risk_adjusted_cost_usd"]), 2)

    allocation = DispatchAllocation(
        asset_id=forecast.asset_id,
        action=chosen["action"],
        time_slot=chosen["time_slot"],
        crew_required=chosen["crew_required"],
        parts_required=chosen["parts_required"],
        planned_cost_usd=chosen["planned_cost_usd"],
        expected_outage_risk_usd=chosen["expected_outage_risk_usd"],
        total_risk_adjusted_cost_usd=chosen["total_risk_adjusted_cost_usd"],
        hazard_prob=chosen["hazard_prob"],
        hazard_upper_bound=chosen["hazard_upper_bound"],
    )

    plan = DispatchPlan(
        as_of_valid=forecast.as_of_valid,
        solver_status=solver_status,
        solve_ms=solve_ms,
        risk_aversion_lambda=risk_lambda,
        total_cost_usd=chosen["total_risk_adjusted_cost_usd"],
        baseline_reactive_cost_usd=round(defer_cost, 2),
        estimated_savings_usd=savings,
        allocations=[allocation],
        binding_constraints=["exactly_one_slot_per_asset", "shift_crew_capacity<=3"],
    )

    comparison_rows: list[dict[str, Any]] = []
    for idx, item in enumerate(candidates):
        comparison_rows.append(
            {
                "label": item["label"],
                "time_slot": item["time_slot"].value,
                "action": item["action"].value,
                "crew_required": item["crew_required"],
                "planned_cost_usd": item["planned_cost_usd"],
                "expected_outage_risk_usd": item["expected_outage_risk_usd"],
                "total_risk_adjusted_cost_usd": item["total_risk_adjusted_cost_usd"],
                "hazard_prob": item["hazard_prob"],
                "hazard_interval": [item["hazard_lower_bound"], item["hazard_upper_bound"]],
                "selected": idx == best_idx,
            }
        )

    return plan, comparison_rows


class OpsInspectorApp:
    """Interactive Ops Inspector application state & JSON API controller."""

    def __init__(
        self,
        store: Any,
        action_engine: Any,
        corpus: Any,
        world_model: Any | None = None,
        demo_windows: dict[str, TelemetryFeatureWindow] | list[TelemetryFeatureWindow] | None = None,
        *,
        default_root_id: str | None = None,
        dataset_info: dict[str, Any] | None = None,
    ) -> None:
        self.store = store
        self.action_engine = action_engine
        self.corpus = corpus
        self.world_model = world_model
        self.default_root_id = default_root_id
        self.dataset_info = dataset_info or {
            "name": "MetroPT-3 / MetroPT-2 Industrial Air Compressor Telemetry",
            "site": "Porto Metro APU Depot Skid",
            "mode": "offline_air_gapped",
            "version": __version__,
        }

        self.demo_windows: dict[str, TelemetryFeatureWindow] = {}
        if isinstance(demo_windows, dict):
            for key, win in demo_windows.items():
                self.demo_windows[str(key)] = (
                    win if isinstance(win, TelemetryFeatureWindow) else TelemetryFeatureWindow.model_validate(win)
                )
        elif isinstance(demo_windows, list):
            for win in demo_windows:
                parsed = (
                    win if isinstance(win, TelemetryFeatureWindow) else TelemetryFeatureWindow.model_validate(win)
                )
                self.demo_windows[parsed.asset_id] = parsed

    # ------------------------------------------------------------------
    # Defensive adapters over store / action_engine / corpus
    # ------------------------------------------------------------------
    def _list_objects(self, as_of_valid: str | None = None, as_of_tx: str | None = None) -> list[dict[str, Any]]:
        for name in ("list_objects", "get_all_objects", "all_objects", "query_objects"):
            fn = getattr(self.store, name, None)
            if callable(fn):
                res = _call_with_supported_kwargs(fn, as_of_valid=as_of_valid, as_of_tx=as_of_tx)
                return [_to_jsonable(item) for item in (res or [])]
        raw = getattr(self.store, "objects", None)
        if isinstance(raw, dict):
            return [_to_jsonable(v) for v in raw.values()]
        if isinstance(raw, list):
            return [_to_jsonable(v) for v in raw]
        return []

    def _list_links(self, as_of_valid: str | None = None, as_of_tx: str | None = None) -> list[dict[str, Any]]:
        for name in ("list_links", "get_all_links", "all_links", "query_links"):
            fn = getattr(self.store, name, None)
            if callable(fn):
                res = _call_with_supported_kwargs(fn, as_of_valid=as_of_valid, as_of_tx=as_of_tx)
                return [_to_jsonable(item) for item in (res or [])]
        raw = getattr(self.store, "links", None)
        if isinstance(raw, dict):
            return [_to_jsonable(v) for v in raw.values()]
        if isinstance(raw, list):
            return [_to_jsonable(v) for v in raw]
        return []

    def _get_object(
        self,
        object_id: str,
        as_of_valid: str | None = None,
        as_of_tx: str | None = None,
    ) -> Any | None:
        fn = getattr(self.store, "get_object", None)
        if callable(fn):
            try:
                return _call_with_supported_kwargs(fn, object_id, as_of_valid=as_of_valid, as_of_tx=as_of_tx)
            except KeyError:
                return None
        raw = getattr(self.store, "objects", None)
        if isinstance(raw, dict):
            return raw.get(object_id)
        for obj in self._list_objects(as_of_valid=as_of_valid, as_of_tx=as_of_tx):
            if obj.get("object_id") == object_id:
                return obj
        return None

    def _list_audit_events(self, run_id: str | None = None) -> list[dict[str, Any]]:
        for owner in (self.store, self.action_engine):
            if owner is None:
                continue
            for name in ("list_audit_events", "get_audit_events", "query_audit_events", "get_audit_log"):
                fn = getattr(owner, name, None)
                if callable(fn):
                    res = _call_with_supported_kwargs(fn, run_id=run_id)
                    events = [_to_jsonable(ev) for ev in (res or [])]
                    if run_id is not None:
                        events = [ev for ev in events if ev.get("run_id") == run_id]
                    return events
            raw = getattr(owner, "audit_events", None)
            if isinstance(raw, list):
                events = [_to_jsonable(ev) for ev in raw]
                if run_id is not None:
                    events = [ev for ev in events if ev.get("run_id") == run_id]
                return events
        return []

    def _list_proposals_raw(self) -> list[Any]:
        if self.action_engine is None:
            return []
        for name in ("list_proposals", "get_proposals", "all_proposals"):
            fn = getattr(self.action_engine, name, None)
            if callable(fn):
                return list(fn() or [])
        raw = getattr(self.action_engine, "proposals", None)
        if isinstance(raw, dict):
            return list(raw.values())
        if isinstance(raw, list):
            return list(raw)
        return []

    def _get_proposal_raw(self, proposal_id: str) -> Any | None:
        if self.action_engine is None:
            return None
        fn = getattr(self.action_engine, "get_proposal", None)
        if callable(fn):
            try:
                res = fn(proposal_id)
                if res is not None:
                    return res
            except KeyError:
                return None
        for p in self._list_proposals_raw():
            pid = p.proposal_id if hasattr(p, "proposal_id") else p.get("proposal_id")
            if pid == proposal_id:
                return p
        return None

    def _count_corpus_docs(self) -> int:
        if self.corpus is None:
            return 0
        for attr in ("documents", "docs", "sections", "chunks"):
            val = getattr(self.corpus, attr, None)
            if val is not None:
                try:
                    return len(val)
                except TypeError:
                    pass
        if hasattr(self.corpus, "__len__"):
            try:
                return len(self.corpus)
            except TypeError:
                pass
        return 0

    def _resolve_default_root(self, objects: list[dict[str, Any]]) -> str:
        if self.default_root_id:
            return self.default_root_id
        priority = {
            ObjectType.PLANT.value: 0,
            ObjectType.LINE.value: 1,
            ObjectType.SKID.value: 2,
            ObjectType.COMPRESSOR.value: 3,
        }
        if objects:
            ranked = sorted(
                objects,
                key=lambda o: (priority.get(str(o.get("object_type", "")), 99), str(o.get("object_id", ""))),
            )
            return str(ranked[0].get("object_id", "skid_apu_01"))
        return "skid_apu_01"

    # ------------------------------------------------------------------
    # REST API handlers
    # ------------------------------------------------------------------
    def get_overview(self) -> dict[str, Any]:
        objects = self._list_objects()
        links = self._list_links()
        proposals = [_to_jsonable(p) for p in self._list_proposals_raw()]
        audit_events = self._list_audit_events()

        pending = sum(
            1 for p in proposals if p.get("status") in (ActionStatus.STAGED_FOR_APPROVAL.value, ActionStatus.PROPOSED.value)
        )
        committed = sum(1 for p in proposals if p.get("status") == ActionStatus.COMMITTED.value)
        rejected = sum(
            1
            for p in proposals
            if p.get("status")
            in (
                ActionStatus.REJECTED_STALE_CONFLICT.value,
                ActionStatus.REJECTED_PRECONDITION.value,
                ActionStatus.REJECTED_BY_SUPERVISOR.value,
                ActionStatus.BLOCKED_FORBIDDEN.value,
            )
        )

        asset_ids: list[str] = []
        for aid in self.demo_windows:
            if aid not in asset_ids:
                asset_ids.append(aid)
        asset_types = {
            ObjectType.COMPRESSOR.value,
            ObjectType.MOTOR.value,
            ObjectType.VFD.value,
            ObjectType.SKID.value,
        }
        for obj in objects:
            oid = str(obj.get("object_id", ""))
            if oid and obj.get("object_type") in asset_types and oid not in asset_ids:
                asset_ids.append(oid)
        if not asset_ids and objects:
            asset_ids.append(str(objects[0].get("object_id", "apu_primary_01")))
        if not asset_ids:
            asset_ids = ["apu_primary_01"]

        run_ids: list[str] = []
        for p in proposals:
            rid = p.get("run_id")
            if rid and rid not in run_ids:
                run_ids.append(str(rid))
        for ev in audit_events:
            rid = ev.get("run_id")
            if rid and rid not in run_ids:
                run_ids.append(str(rid))

        return {
            "counts": {
                "objects": len(objects),
                "links": len(links),
                "proposals_total": len(proposals),
                "proposals_pending": pending,
                "proposals_committed": committed,
                "proposals_rejected": rejected,
                "audit_events": len(audit_events),
                "corpus_docs": self._count_corpus_docs(),
            },
            "default_root_id": self._resolve_default_root(objects),
            "object_ids": [str(o.get("object_id")) for o in objects if o.get("object_id")],
            "asset_ids": asset_ids,
            "run_ids": run_ids,
            "dataset_info": self.dataset_info,
            "server_time_utc": to_iso(utc_now()),
        }

    def get_subgraph(
        self,
        root_id: str,
        as_of_valid: str | None = None,
        as_of_tx: str | None = None,
    ) -> dict[str, Any]:
        fn = getattr(self.store, "get_subgraph", None)
        if callable(fn):
            raw = _call_with_supported_kwargs(fn, root_id, as_of_valid=as_of_valid, as_of_tx=as_of_tx)
            if isinstance(raw, dict):
                objects = [_to_jsonable(o) for o in raw.get("objects", raw.get("nodes", []))]
                links = [_to_jsonable(lnk) for lnk in raw.get("links", raw.get("edges", []))]
                root_obj = _to_jsonable(raw["root"]) if "root" in raw else None
                if root_obj and all(o.get("object_id") != root_obj.get("object_id") for o in objects):
                    objects.insert(0, root_obj)
                return {
                    "root_id": root_id,
                    "as_of_valid": as_of_valid or to_iso(utc_now()),
                    "as_of_tx": as_of_tx or to_iso(utc_now()),
                    "objects": objects,
                    "links": links,
                }
            if isinstance(raw, tuple) and len(raw) == 2:
                return {
                    "root_id": root_id,
                    "as_of_valid": as_of_valid or to_iso(utc_now()),
                    "as_of_tx": as_of_tx or to_iso(utc_now()),
                    "objects": [_to_jsonable(o) for o in raw[0]],
                    "links": [_to_jsonable(lnk) for lnk in raw[1]],
                }
            if hasattr(raw, "objects") and hasattr(raw, "links"):
                return {
                    "root_id": root_id,
                    "as_of_valid": as_of_valid or to_iso(utc_now()),
                    "as_of_tx": as_of_tx or to_iso(utc_now()),
                    "objects": [_to_jsonable(o) for o in raw.objects],
                    "links": [_to_jsonable(lnk) for lnk in raw.links],
                }

        # Fallback BFS over list_objects + list_links
        all_objs = self._list_objects(as_of_valid=as_of_valid, as_of_tx=as_of_tx)
        all_links = self._list_links(as_of_valid=as_of_valid, as_of_tx=as_of_tx)
        by_id = {str(o.get("object_id")): o for o in all_objs if o.get("object_id")}

        visited: set[str] = set()
        queue: list[str] = [root_id] if root_id in by_id else []
        sub_links: list[dict[str, Any]] = []
        seen_links: set[str] = set()
        while queue:
            curr = queue.pop(0)
            if curr in visited:
                continue
            visited.add(curr)
            for lnk in all_links:
                src = str(lnk.get("source_id", ""))
                dst = str(lnk.get("target_id", ""))
                lid = str(lnk.get("link_id", f"{src}->{dst}"))
                if src == curr or dst == curr:
                    if lid not in seen_links:
                        seen_links.add(lid)
                        sub_links.append(lnk)
                    nxt = dst if src == curr else src
                    if nxt in by_id and nxt not in visited:
                        queue.append(nxt)

        sub_objects = [by_id[oid] for oid in visited if oid in by_id]
        if not sub_objects and root_id == "all":
            sub_objects = all_objs
            sub_links = all_links

        return {
            "root_id": root_id,
            "as_of_valid": as_of_valid or to_iso(utc_now()),
            "as_of_tx": as_of_tx or to_iso(utc_now()),
            "objects": sub_objects,
            "links": sub_links,
        }

    def get_forecast(self, asset_id: str, risk_lambda: float = 0.5) -> dict[str, Any]:
        t0 = time.perf_counter()
        window = self.demo_windows.get(asset_id)
        if window is None:
            obj = self._get_object(asset_id)
            props = {}
            if obj is not None:
                obj_dict = _to_jsonable(obj)
                if isinstance(obj_dict, dict):
                    props = obj_dict.get("properties") or {}
            window = _default_telemetry_window(asset_id, props)

        forecast: WorldForecast | None = None
        if self.world_model is not None:
            for fn_name in ("forecast", "predict", "predict_counterfactuals"):
                fn = getattr(self.world_model, fn_name, None)
                if callable(fn):
                    res = _call_with_supported_kwargs(fn, window)
                    if isinstance(res, WorldForecast):
                        forecast = res
                    elif isinstance(res, dict):
                        forecast = WorldForecast.model_validate(res)
                    break

        if forecast is None:
            forecast = _analytical_world_forecast(window)

        dispatch_plan, slot_comparison = _solve_single_asset_milp(forecast, risk_lambda=risk_lambda)
        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return {
            "asset_id": asset_id,
            "window": _to_jsonable(window),
            "forecast": _to_jsonable(forecast),
            "dispatch_plan": _to_jsonable(dispatch_plan),
            "slot_comparison": slot_comparison,
            "total_ms": total_ms,
        }

    def get_proposals(self) -> dict[str, Any]:
        proposals = [_to_jsonable(p) for p in self._list_proposals_raw()]
        # Enrich with current store versions so UI can immediately visualize staleness
        for p in proposals:
            captured = p.get("captured_versions") or {}
            current_versions: dict[str, int | None] = {}
            stale_objects: list[str] = []
            for obj_id, cap_ver in captured.items():
                obj = self._get_object(str(obj_id))
                cur_ver = None
                if obj is not None:
                    od = _to_jsonable(obj)
                    if isinstance(od, dict) and od.get("object_version") is not None:
                        cur_ver = int(od["object_version"])
                current_versions[str(obj_id)] = cur_ver
                if cur_ver is not None and int(cap_ver) != cur_ver:
                    stale_objects.append(str(obj_id))
            p["current_versions"] = current_versions
            p["is_stale"] = len(stale_objects) > 0
            p["stale_objects"] = stale_objects
        return {"proposals": proposals, "count": len(proposals)}

    def _compute_version_diff(self, proposal_dict: dict[str, Any]) -> list[dict[str, Any]]:
        captured = proposal_dict.get("captured_versions") or {}
        diffs: list[dict[str, Any]] = []
        for obj_id, cap_ver in captured.items():
            obj = self._get_object(str(obj_id))
            cur_ver = None
            if obj is not None:
                od = _to_jsonable(obj)
                if isinstance(od, dict) and od.get("object_version") is not None:
                    cur_ver = int(od["object_version"])
            diffs.append(
                {
                    "object_id": str(obj_id),
                    "captured_version": int(cap_ver),
                    "current_version": cur_ver,
                    "stale": cur_ver is not None and cur_ver != int(cap_ver),
                }
            )
        return diffs

    def approve_proposal(self, proposal_id: str, approved_by: str = "supervisor_ui") -> dict[str, Any]:
        if self.action_engine is None:
            raise RuntimeError("ActionEngine is not configured")

        approve_fn = getattr(self.action_engine, "approve_and_commit", None)
        if not callable(approve_fn):
            raise RuntimeError("ActionEngine does not expose approve_and_commit")

        try:
            result = _call_with_supported_kwargs(
                approve_fn,
                proposal_id,
                approved_by=approved_by,
                approver=approved_by,
                actor=approved_by,
            )
            proposal_dict = _to_jsonable(result)
        except StaleVersionError as exc:
            existing = self._get_proposal_raw(proposal_id)
            if existing is not None:
                proposal_dict = _to_jsonable(existing)
                proposal_dict["status"] = ActionStatus.REJECTED_STALE_CONFLICT.value
                proposal_dict["verdict_reason"] = str(exc)
            else:
                proposal_dict = {
                    "proposal_id": proposal_id,
                    "status": ActionStatus.REJECTED_STALE_CONFLICT.value,
                    "verdict_reason": str(exc),
                    "captured_versions": {},
                }

        if not isinstance(proposal_dict, dict):
            proposal_dict = {"proposal_id": proposal_id, "result": proposal_dict}

        version_diff = self._compute_version_diff(proposal_dict)
        response = dict(proposal_dict)
        response["version_diff"] = version_diff
        response["proposal"] = proposal_dict
        return response

    def reject_proposal(
        self,
        proposal_id: str,
        rejected_by: str = "supervisor_ui",
        reason: str = "Rejected by supervisor in Ops Inspector",
    ) -> dict[str, Any]:
        if self.action_engine is None:
            raise RuntimeError("ActionEngine is not configured")

        for fn_name in ("reject_proposal", "reject"):
            fn = getattr(self.action_engine, fn_name, None)
            if callable(fn):
                res = _call_with_supported_kwargs(
                    fn,
                    proposal_id,
                    rejected_by=rejected_by,
                    actor=rejected_by,
                    reason=reason,
                )
                proposal_dict = _to_jsonable(res)
                return {**proposal_dict, "proposal": proposal_dict}

        existing = self._get_proposal_raw(proposal_id)
        if existing is None:
            raise KeyError(f"Proposal not found: {proposal_id}")
        if isinstance(existing, ActionProposal):
            updated = existing.model_copy(
                update={
                    "status": ActionStatus.REJECTED_BY_SUPERVISOR,
                    "verdict_reason": reason,
                    "approved_by": rejected_by,
                }
            )
            raw_store = getattr(self.action_engine, "proposals", None)
            if isinstance(raw_store, dict):
                raw_store[proposal_id] = updated
            proposal_dict = _to_jsonable(updated)
            return {**proposal_dict, "proposal": proposal_dict}
        if isinstance(existing, dict):
            existing["status"] = ActionStatus.REJECTED_BY_SUPERVISOR.value
            existing["verdict_reason"] = reason
            return {**existing, "proposal": existing}
        raise RuntimeError(f"Unable to reject proposal {proposal_id}")

    def simulate_conflict(
        self,
        proposal_id: str,
        technician: str = "field_tech_shift_b",
        note: str = "Concurrent CMMS/SCADA inspection updated asset state",
    ) -> dict[str, Any]:
        """Increment target object's ``object_version`` in ``store`` to trigger OCC stale conflict."""
        proposal = self._get_proposal_raw(proposal_id)
        if proposal is None:
            raise KeyError(f"Proposal not found: {proposal_id}")
        prop_dict = _to_jsonable(proposal)
        target_id = str(prop_dict.get("target_object_id", ""))
        captured = prop_dict.get("captured_versions") or {}
        if not target_id and captured:
            target_id = str(next(iter(captured.keys())))
        if not target_id:
            raise ValueError(f"Proposal {proposal_id} has no target_object_id")

        current = self._get_object(target_id)
        if current is None:
            raise KeyError(f"Target object not found in store: {target_id}")

        current_dict = _to_jsonable(current)
        prev_version = int(current_dict.get("object_version", 1))
        next_version = prev_version + 1
        now_iso = to_iso(utc_now())

        new_props = dict(current_dict.get("properties") or {})
        new_props.update(
            {
                "last_technician_edit_by": technician,
                "last_technician_note": note,
                "last_technician_edit_at": now_iso,
                "concurrent_edit_count": int(new_props.get("concurrent_edit_count", 0)) + 1,
            }
        )

        updated_obj = OntologyObject.model_validate(
            {
                **current_dict,
                "object_version": next_version,
                "tx_from": now_iso,
                "properties": new_props,
            }
        )

        # Persist update using whichever mutator the store implements
        mutated = False
        upsert_fn = getattr(self.store, "upsert_object", None)
        update_fn = getattr(self.store, "update_object", None)
        put_fn = getattr(self.store, "put_object", None)

        if callable(update_fn):
            try:
                _call_with_supported_kwargs(
                    update_fn,
                    target_id,
                    properties=new_props,
                    valid_from=current_dict.get("valid_from", now_iso),
                    tx_time=now_iso,
                    actor=technician,
                )
                mutated = True
            except TypeError:
                mutated = False

        if not mutated and callable(upsert_fn):
            _call_with_supported_kwargs(upsert_fn, updated_obj)
            mutated = True
        elif not mutated and callable(put_fn):
            _call_with_supported_kwargs(put_fn, updated_obj)
            mutated = True

        after = self._get_object(target_id)
        after_version = int(_to_jsonable(after).get("object_version", prev_version)) if after is not None else prev_version

        # If update_object did not bump version (e.g. simple mock), fallback to upsert/direct dict
        if after_version <= prev_version:
            if callable(upsert_fn):
                _call_with_supported_kwargs(upsert_fn, updated_obj)
                after = self._get_object(target_id)
                after_version = (
                    int(_to_jsonable(after).get("object_version", prev_version)) if after is not None else prev_version
                )
            if after_version <= prev_version and isinstance(getattr(self.store, "objects", None), dict):
                self.store.objects[target_id] = updated_obj
                after_version = next_version

        captured_ver = captured.get(target_id)
        return {
            "ok": True,
            "proposal_id": proposal_id,
            "target_object_id": target_id,
            "previous_version": prev_version,
            "new_version": after_version,
            "captured_version": captured_ver,
            "conflict_armed": captured_ver is not None and int(captured_ver) != after_version,
            "technician": technician,
            "message": (
                f"Simulated concurrent technician edit on {target_id} "
                f"(v{prev_version} -> v{after_version}). Approving {proposal_id} will now trigger "
                f"REJECTED_STALE_CONFLICT."
            ),
        }

    def get_replay(self, run_id: str) -> dict[str, Any]:
        if run_id in ("", "latest"):
            overview = self.get_overview()
            run_ids = overview.get("run_ids") or []
            if not run_ids:
                return {"run_id": run_id, "events": [], "proposals": []}
            run_id = run_ids[-1]

        replay_fn = getattr(self.action_engine, "replay_run", None) if self.action_engine is not None else None
        if callable(replay_fn):
            payload = _to_jsonable(replay_fn(run_id))
            if isinstance(payload, dict):
                payload.setdefault("run_id", run_id)
                if "events" not in payload and "audit_events" in payload:
                    payload["events"] = payload["audit_events"]
                return payload
            return {"run_id": run_id, "replay": payload}

        events = self._list_audit_events(run_id=run_id)
        proposals = [
            _to_jsonable(p)
            for p in self._list_proposals_raw()
            if _to_jsonable(p).get("run_id") == run_id
        ]
        return {
            "run_id": run_id,
            "events": events,
            "audit_events": events,
            "proposals": proposals,
        }


def render_inspector_html(
    title: str = "FieldGraph Ops Inspector",
    overview: dict[str, Any] | None = None,
) -> str:
    """Render the zero-build, 100% offline/air-gapped Ops Inspector single-page HTML app."""
    initial_json = json.dumps(overview or {}, separators=(",", ":")).replace("</", "<\\/")
    safe_title = title.replace("<", "&lt;").replace(">", "&gt;")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{safe_title}</title>
  <style>
    :root {{
      --slate-950: #0b1120;
      --slate-900: #0f172a;
      --slate-800: #1e293b;
      --slate-700: #334155;
      --slate-500: #64748b;
      --slate-300: #cbd5e1;
      --slate-200: #e2e8f0;
      --slate-100: #f1f5f9;
      --white: #ffffff;
      --blue-600: #2563eb;
      --blue-700: #1d4ed8;
      --emerald-600: #059669;
      --emerald-50: #ecfdf5;
      --amber-600: #d97706;
      --amber-50: #fffbeb;
      --rose-600: #dc2626;
      --rose-50: #fef2f2;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: var(--sans);
      background: var(--slate-100);
      color: var(--slate-900);
      line-height: 1.45;
    }}
    header {{
      background: var(--slate-900);
      color: var(--white);
      padding: 14px 24px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      border-bottom: 1px solid var(--slate-700);
      position: sticky;
      top: 0;
      z-index: 20;
    }}
    .brand {{
      display: flex;
      align-items: center;
      gap: 12px;
    }}
    .brand-mark {{
      width: 32px;
      height: 32px;
      border-radius: 6px;
      background: linear-gradient(135deg, #2563eb, #0ea5e9);
      display: grid;
      place-items: center;
      font-weight: 800;
      font-family: var(--mono);
      font-size: 14px;
    }}
    .brand h1 {{
      margin: 0;
      font-size: 16px;
      font-weight: 700;
      letter-spacing: 0.02em;
    }}
    .brand small {{
      display: block;
      color: #94a3b8;
      font-size: 11px;
      font-family: var(--mono);
    }}
    .header-actions {{
      display: flex;
      align-items: center;
      gap: 10px;
    }}
    .pill {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 700;
      font-family: var(--mono);
      letter-spacing: 0.03em;
    }}
    .pill-offline {{ background: #064e3b; color: #6ee7b7; border: 1px solid #059669; }}
    .pill-info {{ background: #1e293b; color: #93c5fd; border: 1px solid #334155; }}
    .btn {{
      appearance: none;
      border: 1px solid var(--slate-300);
      background: var(--white);
      color: var(--slate-900);
      padding: 6px 12px;
      border-radius: 6px;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.12s ease, border-color 0.12s ease;
    }}
    .btn:hover {{ background: var(--slate-100); }}
    .btn-primary {{ background: var(--blue-600); color: var(--white); border-color: var(--blue-600); }}
    .btn-primary:hover {{ background: var(--blue-700); }}
    .btn-approve {{ background: var(--emerald-600); color: var(--white); border-color: var(--emerald-600); }}
    .btn-approve:hover {{ background: #047857; }}
    .btn-conflict {{ background: var(--amber-50); color: #92400e; border-color: #f59e0b; }}
    .btn-conflict:hover {{ background: #fef3c7; }}
    .btn-reject {{ background: var(--rose-50); color: #991b1b; border-color: #fca5a5; }}
    .btn-reject:hover {{ background: #fee2e2; }}
    .btn-dark {{ background: var(--slate-800); color: var(--white); border-color: var(--slate-700); }}
    .btn-dark:hover {{ background: var(--slate-700); }}

    main {{
      max-width: 1440px;
      margin: 0 auto;
      padding: 18px 24px 36px;
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 12px;
      margin-bottom: 18px;
    }}
    .kpi-card {{
      background: var(--white);
      border: 1px solid var(--slate-200);
      border-radius: 10px;
      padding: 12px 16px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }}
    .kpi-label {{
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--slate-500);
      font-weight: 700;
    }}
    .kpi-value {{
      font-size: 24px;
      font-weight: 800;
      font-family: var(--mono);
      color: var(--slate-900);
      margin-top: 2px;
    }}
    .kpi-sub {{
      font-size: 11px;
      color: var(--slate-500);
      margin-top: 2px;
    }}

    .panel-grid {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 18px;
    }}
    @media (max-width: 1060px) {{
      .panel-grid {{ grid-template-columns: 1fr; }}
    }}
    .card {{
      background: var(--white);
      border: 1px solid var(--slate-200);
      border-radius: 12px;
      overflow: hidden;
      box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
      display: flex;
      flex-direction: column;
    }}
    .card-header {{
      background: var(--slate-900);
      color: var(--white);
      padding: 11px 16px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      flex-wrap: wrap;
    }}
    .card-header h2 {{
      margin: 0;
      font-size: 14px;
      font-weight: 700;
      letter-spacing: 0.01em;
    }}
    .card-toolbar {{
      background: var(--slate-100);
      border-bottom: 1px solid var(--slate-200);
      padding: 8px 16px;
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
      font-size: 12px;
    }}
    .card-toolbar select, .card-toolbar input {{
      padding: 5px 8px;
      border-radius: 6px;
      border: 1px solid var(--slate-300);
      font-size: 12px;
      font-family: var(--mono);
      background: var(--white);
      color: var(--slate-900);
    }}
    .card-body {{
      padding: 14px 16px;
      overflow-x: auto;
    }}

    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 12px;
    }}
    th {{
      text-align: left;
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--slate-500);
      border-bottom: 2px solid var(--slate-200);
      padding: 7px 8px;
    }}
    td {{
      border-bottom: 1px solid var(--slate-200);
      padding: 7px 8px;
      vertical-align: top;
    }}
    tr.row-optimal {{
      background: var(--emerald-50);
      font-weight: 600;
    }}
    .mono {{ font-family: var(--mono); }}
    .badge {{
      display: inline-block;
      padding: 2px 7px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 700;
      font-family: var(--mono);
      border: 1px solid transparent;
    }}
    .badge-ver {{ background: #eff6ff; color: #1d4ed8; border-color: #bfdbfe; }}
    .badge-type {{ background: #f1f5f9; color: #334155; border-color: #cbd5e1; }}
    .badge-committed {{ background: var(--emerald-50); color: #065f46; border-color: #6ee7b7; }}
    .badge-staged {{ background: var(--amber-50); color: #92400e; border-color: #fcd34d; }}
    .badge-conflict {{ background: var(--rose-50); color: #991b1b; border-color: #fca5a5; }}
    .badge-blocked {{ background: #450a0a; color: #fecaca; border-color: #dc2626; }}
    .badge-tier1 {{ background: #ecfeff; color: #155e75; border-color: #a5f3fc; }}
    .badge-tier2 {{ background: #fffbeb; color: #92400e; border-color: #fcd34d; }}
    .badge-tier3 {{ background: #fef2f2; color: #991b1b; border-color: #fca5a5; }}

    .proposal-card {{
      border: 1px solid var(--slate-200);
      border-radius: 10px;
      padding: 12px;
      margin-bottom: 12px;
      background: #fcfdff;
    }}
    .proposal-top {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      flex-wrap: wrap;
      margin-bottom: 6px;
    }}
    .proposal-meta {{
      font-size: 11px;
      color: var(--slate-500);
      font-family: var(--mono);
      margin-bottom: 6px;
    }}
    .proposal-actions {{
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
      margin-top: 10px;
    }}
    .verdict-box {{
      margin-top: 8px;
      padding: 8px 10px;
      border-radius: 6px;
      font-size: 12px;
      font-family: var(--mono);
    }}
    .verdict-conflict {{ background: var(--rose-50); border: 1px solid #fca5a5; color: #991b1b; }}
    .verdict-ok {{ background: var(--emerald-50); border: 1px solid #6ee7b7; color: #065f46; }}
    .citation-list {{
      display: flex;
      gap: 6px;
      flex-wrap: wrap;
      margin-top: 6px;
    }}
    .citation-chip {{
      background: var(--slate-100);
      border: 1px solid var(--slate-300);
      border-radius: 5px;
      padding: 2px 6px;
      font-size: 11px;
      font-family: var(--mono);
    }}
    .svg-wrap {{
      background: #f8fafc;
      border: 1px solid var(--slate-200);
      border-radius: 8px;
      padding: 10px;
      margin-bottom: 12px;
    }}
    .metrics-strip {{
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      margin-bottom: 10px;
      font-size: 12px;
      font-family: var(--mono);
    }}
    .toast {{
      position: fixed;
      right: 20px;
      bottom: 20px;
      max-width: 460px;
      padding: 12px 16px;
      border-radius: 10px;
      color: var(--white);
      background: var(--slate-900);
      border: 1px solid var(--slate-700);
      box-shadow: 0 10px 25px rgba(15, 23, 42, 0.25);
      font-size: 13px;
      display: none;
      z-index: 50;
    }}
    .toast.show {{ display: block; }}
    .toast.toast-ok {{ border-left: 5px solid #10b981; }}
    .toast.toast-conflict {{ border-left: 5px solid #ef4444; }}
    .toast.toast-warn {{ border-left: 5px solid #f59e0b; }}
    .link-pills {{
      margin-top: 10px;
      display: flex;
      gap: 6px;
      flex-wrap: wrap;
    }}
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <div class="brand-mark">FG</div>
      <div>
        <h1>{safe_title}</h1>
        <small id="dataset-subtitle">Bi-Temporal Operational Ontology + Conformal World Model + HiGHS MILP</small>
      </div>
    </div>
    <div class="header-actions">
      <span class="pill pill-offline">OFFLINE / AIR-GAPPED</span>
      <span class="pill pill-info" id="latency-pill">MILP: -- ms</span>
      <button class="btn btn-dark" id="reload-all-btn" type="button">Refresh Console</button>
    </div>
  </header>

  <main>
    <section class="kpi-grid" aria-label="Overview metrics">
      <div class="kpi-card">
        <div class="kpi-label">Ontology Objects</div>
        <div class="kpi-value" id="kpi-objects">--</div>
        <div class="kpi-sub">ISA-95 bi-temporal nodes</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Topology Links</div>
        <div class="kpi-value" id="kpi-links">--</div>
        <div class="kpi-sub">Provenance-tracked edges</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Pending Tier-2 Queue</div>
        <div class="kpi-value" id="kpi-pending">--</div>
        <div class="kpi-sub">Awaiting supervisor sign-off</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Audit Events</div>
        <div class="kpi-value" id="kpi-audit">--</div>
        <div class="kpi-sub">Deterministic replay log</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">MILP Dispatch Latency</div>
        <div class="kpi-value" id="kpi-milp">--</div>
        <div class="kpi-sub">HiGHS solver target &lt; 5 ms</div>
      </div>
    </section>

    <div class="panel-grid">
      <!-- Panel 1: Asset Subgraph & Provenance Table -->
      <section class="card" id="panel-subgraph">
        <div class="card-header">
          <h2>1. Asset Subgraph &amp; Provenance Table</h2>
          <span class="pill pill-info">ISA-95 Bi-Temporal</span>
        </div>
        <div class="card-toolbar">
          <label for="subgraph-root">Root:</label>
          <select id="subgraph-root"></select>
          <label for="subgraph-valid">valid_time:</label>
          <input id="subgraph-valid" type="text" placeholder="latest (ISO-8601)" size="20" />
          <label for="subgraph-tx">tx_time:</label>
          <input id="subgraph-tx" type="text" placeholder="latest (ISO-8601)" size="20" />
          <button class="btn btn-primary" id="subgraph-load-btn" type="button">Query</button>
        </div>
        <div class="card-body">
          <table>
            <thead>
              <tr>
                <th>Object ID</th>
                <th>ISA-95 Type</th>
                <th>Version</th>
                <th>Key Properties</th>
                <th>Raw PLC / Provenance</th>
              </tr>
            </thead>
            <tbody id="subgraph-tbody">
              <tr><td colspan="5">Loading subgraph...</td></tr>
            </tbody>
          </table>
          <div class="link-pills" id="subgraph-links"></div>
        </div>
      </section>

      <!-- Panel 2: Conformal World Model & MILP Counterfactual Panel -->
      <section class="card" id="panel-forecast">
        <div class="card-header">
          <h2>2. Conformal World Model &amp; MILP Counterfactuals</h2>
          <span class="pill pill-info">HiGHS &lt; 5 ms</span>
        </div>
        <div class="card-toolbar">
          <label for="forecast-asset">Asset:</label>
          <select id="forecast-asset"></select>
          <button class="btn btn-primary" id="forecast-load-btn" type="button">Run Forecast + MILP</button>
        </div>
        <div class="card-body">
          <div class="metrics-strip" id="forecast-metrics"></div>
          <div class="svg-wrap" id="hazard-svg-container"></div>
          <table>
            <thead>
              <tr>
                <th>Dispatch Option</th>
                <th>Action</th>
                <th>Hazard [90% CI]</th>
                <th>Planned ($)</th>
                <th>Outage Risk ($)</th>
                <th>Risk-Adj Total ($)</th>
              </tr>
            </thead>
            <tbody id="milp-tbody">
              <tr><td colspan="6">Loading forecast...</td></tr>
            </tbody>
          </table>
        </div>
      </section>

      <!-- Panel 3: Tier-2 Supervisor Approval Queue -->
      <section class="card" id="panel-proposals">
        <div class="card-header">
          <h2>3. Tier-2 Supervisor Approval Queue (OCC Kinetic Actions)</h2>
          <span class="pill pill-info">Optimistic Concurrency</span>
        </div>
        <div class="card-toolbar">
          <span>Approve executes OCC version verification. Use <strong>Simulate Concurrent Tech Edit</strong> first to trigger live <code>REJECTED_STALE_CONFLICT</code>.</span>
        </div>
        <div class="card-body" id="proposals-container">
          Loading proposals...
        </div>
      </section>

      <!-- Panel 4: Bi-Temporal Replay Inspector -->
      <section class="card" id="panel-replay">
        <div class="card-header">
          <h2>4. Bi-Temporal Replay Inspector</h2>
          <span class="pill pill-info">valid_time vs tx_time</span>
        </div>
        <div class="card-toolbar">
          <label for="replay-run-select">Run ID:</label>
          <select id="replay-run-select"></select>
          <button class="btn btn-primary" id="replay-load-btn" type="button">Load Replay</button>
        </div>
        <div class="card-body">
          <table>
            <thead>
              <tr>
                <th>tx_time (Recorded)</th>
                <th>valid_time (World)</th>
                <th>Event</th>
                <th>Actor</th>
                <th>Details</th>
              </tr>
            </thead>
            <tbody id="replay-tbody">
              <tr><td colspan="5">Select a run to inspect deterministic audit replay.</td></tr>
            </tbody>
          </table>
        </div>
      </section>
    </div>
  </main>

  <div class="toast" id="toast" role="status" aria-live="polite"></div>

  <script>
    const INITIAL_OVERVIEW = {initial_json};
    let lastProposalDiffs = {{}};

    function esc(val) {{
      return String(val ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
    }}

    function showToast(message, kind = "ok") {{
      const el = document.getElementById("toast");
      el.textContent = message;
      el.className = "toast show toast-" + kind;
      clearTimeout(window._toastTimer);
      window._toastTimer = setTimeout(() => {{ el.classList.remove("show"); }}, 6500);
    }}

    async function apiJson(url, options = {{}}) {{
      const res = await fetch(url, {{
        headers: {{ "Content-Type": "application/json", ...(options.headers || {{}}) }},
        ...options,
      }});
      const data = await res.json();
      if (!res.ok) {{
        throw new Error(data.error || ("HTTP " + res.status));
      }}
      return data;
    }}

    function statusBadgeClass(status) {{
      if (status === "COMMITTED") return "badge-committed";
      if (status === "STAGED_FOR_APPROVAL" || status === "PROPOSED") return "badge-staged";
      if (status === "BLOCKED_FORBIDDEN") return "badge-blocked";
      return "badge-conflict";
    }}

    function tierBadge(tier) {{
      if (Number(tier) === 1) return '<span class="badge badge-tier1">TIER-1 AUTO</span>';
      if (Number(tier) === 2) return '<span class="badge badge-tier2">TIER-2 HITL</span>';
      if (Number(tier) === 3) return '<span class="badge badge-tier3">TIER-3 FORBIDDEN</span>';
      return '<span class="badge badge-type">TIER-' + esc(tier) + '</span>';
    }}

    function fmtUsd(n) {{
      return "$" + Number(n || 0).toLocaleString("en-US", {{ minimumFractionDigits: 0, maximumFractionDigits: 0 }});
    }}

    function populateSelect(selectId, items, preferred) {{
      const sel = document.getElementById(selectId);
      const prev = sel.value;
      sel.innerHTML = "";
      (items || []).forEach(item => {{
        const opt = document.createElement("option");
        opt.value = item;
        opt.textContent = item;
        sel.appendChild(opt);
      }});
      if (prev && items.includes(prev)) sel.value = prev;
      else if (preferred && items.includes(preferred)) sel.value = preferred;
    }}

    async function loadOverview() {{
      const data = await apiJson("/api/overview");
      const c = data.counts || {{}};
      document.getElementById("kpi-objects").textContent = c.objects ?? 0;
      document.getElementById("kpi-links").textContent = c.links ?? 0;
      document.getElementById("kpi-pending").textContent = c.proposals_pending ?? 0;
      document.getElementById("kpi-audit").textContent = c.audit_events ?? 0;
      if (data.dataset_info && data.dataset_info.name) {{
        document.getElementById("dataset-subtitle").textContent =
          data.dataset_info.name + " // " + (data.dataset_info.site || "FieldGraph");
      }}
      populateSelect("subgraph-root", data.object_ids || [data.default_root_id], data.default_root_id);
      populateSelect("forecast-asset", data.asset_ids || ["apu_primary_01"], (data.asset_ids || [])[0]);
      populateSelect("replay-run-select", data.run_ids || [], (data.run_ids || [])[0]);
      return data;
    }}

    async function loadSubgraph() {{
      const root = document.getElementById("subgraph-root").value || "skid_apu_01";
      const valid = document.getElementById("subgraph-valid").value.trim();
      const tx = document.getElementById("subgraph-tx").value.trim();
      const params = new URLSearchParams();
      if (valid) params.set("as_of_valid", valid);
      if (tx) params.set("as_of_tx", tx);
      const qs = params.toString() ? "?" + params.toString() : "";
      const data = await apiJson("/api/subgraph/" + encodeURIComponent(root) + qs);

      const tbody = document.getElementById("subgraph-tbody");
      const objs = data.objects || [];
      if (!objs.length) {{
        tbody.innerHTML = '<tr><td colspan="5">No ontology objects found for root ' + esc(root) + '.</td></tr>';
      }} else {{
        tbody.innerHTML = objs.map(o => {{
          const props = Object.entries(o.properties || {{}})
            .slice(0, 4)
            .map(([k, v]) => '<span class="mono">' + esc(k) + "=" + esc(v) + "</span>")
            .join("<br>");
          const prov = o.provenance || {{}};
          const provText = [prov.source_system, prov.raw_tag, prov.record_id].filter(Boolean).join(" | ");
          return `<tr>
            <td class="mono"><strong>${{esc(o.object_id)}}</strong></td>
            <td><span class="badge badge-type">${{esc(o.object_type)}}</span></td>
            <td><span class="badge badge-ver">v${{esc(o.object_version)}}</span></td>
            <td>${{props || "-"}}</td>
            <td class="mono">${{esc(provText || "-")}}</td>
          </tr>`;
        }}).join("");
      }}

      const linksDiv = document.getElementById("subgraph-links");
      const links = data.links || [];
      linksDiv.innerHTML = links.map(l =>
        `<span class="citation-chip">${{esc(l.source_id)}} --[${{esc(l.link_type)}}]--&gt; ${{esc(l.target_id)}}</span>`
      ).join("");
    }}

    function renderHazardSvg(counterfactuals) {{
      const width = 560;
      const rowH = 34;
      const topPad = 24;
      const leftPad = 165;
      const rightPad = 78;
      const plotW = width - leftPad - rightPad;
      const height = topPad + counterfactuals.length * rowH + 24;
      const colors = ["#dc2626", "#d97706", "#2563eb", "#059669"];

      const rows = counterfactuals.map((cf, i) => {{
        const y = topPad + i * rowH + 14;
        const lo = Math.max(0, Math.min(1, cf.hazard_interval[0]));
        const hi = Math.max(0, Math.min(1, cf.hazard_interval[1]));
        const pt = Math.max(0, Math.min(1, cf.hazard_prob));
        const xLo = leftPad + lo * plotW;
        const xHi = leftPad + hi * plotW;
        const xPt = leftPad + pt * plotW;
        const color = colors[i % colors.length];
        const label = cf.action.replace(/_/g, " ");
        return `
          <text x="${{leftPad - 8}}" y="${{y + 4}}" text-anchor="end" font-size="11" font-family="ui-monospace, monospace" fill="#1e293b">${{esc(label)}}</text>
          <line x1="${{leftPad}}" y1="${{y}}" x2="${{leftPad + plotW}}" y2="${{y}}" stroke="#e2e8f0" stroke-width="1" />
          <line x1="${{xLo.toFixed(1)}}" y1="${{y}}" x2="${{xHi.toFixed(1)}}" y2="${{y}}" stroke="${{color}}" stroke-width="6" stroke-linecap="round" opacity="0.32" />
          <circle cx="${{xPt.toFixed(1)}}" cy="${{y}}" r="5" fill="${{color}}" />
          <text x="${{leftPad + plotW + 8}}" y="${{y + 4}}" font-size="11" font-family="ui-monospace, monospace" fill="#334155">${{(pt * 100).toFixed(1)}}%</text>
        `;
      }}).join("");

      const ticks = [0, 0.25, 0.5, 0.75, 1.0].map(t => {{
        const x = leftPad + t * plotW;
        return `
          <line x1="${{x.toFixed(1)}}" y1="${{topPad - 4}}" x2="${{x.toFixed(1)}}" y2="${{height - 20}}" stroke="#cbd5e1" stroke-dasharray="2,3" />
          <text x="${{x.toFixed(1)}}" y="${{height - 6}}" text-anchor="middle" font-size="10" font-family="ui-monospace, monospace" fill="#64748b">${{Math.round(t * 100)}}%</text>
        `;
      }}).join("");

      return `<svg viewBox="0 0 ${{width}} ${{height}}" width="100%" role="img" aria-label="Conformal Hazard Probability Intervals">
        <text x="${{leftPad}}" y="14" font-size="11" font-weight="700" font-family="ui-sans-serif, sans-serif" fill="#0f172a">12h Failure Hazard Probability (90% Conformal Interval)</text>
        ${{ticks}}
        ${{rows}}
      </svg>`;
    }}

    async function loadForecast() {{
      const asset = document.getElementById("forecast-asset").value || "apu_primary_01";
      const data = await apiJson("/api/forecast/" + encodeURIComponent(asset));
      const fc = data.forecast || {{}};
      const plan = data.dispatch_plan || {{}};
      const solveMs = Number(plan.solve_ms ?? data.total_ms ?? 0).toFixed(2);

      document.getElementById("kpi-milp").textContent = solveMs + " ms";
      document.getElementById("latency-pill").textContent = "MILP: " + solveMs + " ms";

      const oodBadge = fc.abstain_recommended
        ? `<span class="badge badge-conflict">ABSTAIN: ${{esc(fc.abstain_reason || "OOD")}}</span>`
        : `<span class="badge badge-committed">IN-DIST (OOD ${{Number(fc.ood_distance || 0).toFixed(2)}} / ${{Number(fc.ood_threshold || 3.5).toFixed(1)}})</span>`;

      document.getElementById("forecast-metrics").innerHTML = `
        ${{oodBadge}}
        <span class="badge badge-type">Solver: ${{esc(plan.solver_status)}} (${{solveMs}} ms)</span>
        <span class="badge badge-ver">Est. Savings: ${{fmtUsd(plan.estimated_savings_usd)}}</span>
      `;

      document.getElementById("hazard-svg-container").innerHTML = renderHazardSvg(fc.counterfactuals || []);

      const tbody = document.getElementById("milp-tbody");
      const rows = data.slot_comparison || [];
      tbody.innerHTML = rows.map(r => `
        <tr class="${{r.selected ? "row-optimal" : ""}}">
          <td>${{esc(r.label)}} ${{r.selected ? '<span class="badge badge-committed">OPTIMAL</span>' : ""}}</td>
          <td class="mono">${{esc(r.action)}}</td>
          <td class="mono">${{(r.hazard_prob * 100).toFixed(1)}}% [${{(r.hazard_interval[0] * 100).toFixed(0)}}-${{(r.hazard_interval[1] * 100).toFixed(0)}}%]</td>
          <td class="mono">${{fmtUsd(r.planned_cost_usd)}}</td>
          <td class="mono">${{fmtUsd(r.expected_outage_risk_usd)}}</td>
          <td class="mono"><strong>${{fmtUsd(r.total_risk_adjusted_cost_usd)}}</strong></td>
        </tr>
      `).join("");
    }}

    async function loadProposals() {{
      const data = await apiJson("/api/proposals");
      const list = data.proposals || [];
      const container = document.getElementById("proposals-container");
      if (!list.length) {{
        container.innerHTML = "<p>No action proposals recorded yet.</p>";
        return;
      }}
      container.innerHTML = list.map(p => {{
        const pid = p.proposal_id;
        const isPending = p.status === "STAGED_FOR_APPROVAL" || p.status === "PROPOSED";
        const capVers = Object.entries(p.captured_versions || {{}})
          .map(([k, v]) => {{
            const cur = (p.current_versions || {{}})[k];
            const stale = cur !== undefined && cur !== null && Number(cur) !== Number(v);
            return `<span class="badge ${{stale ? "badge-conflict" : "badge-ver"}}">${{esc(k)}}: cap v${{esc(v)}}${{stale ? " != live v" + esc(cur) : ""}}</span>`;
          }}).join(" ");

        const cites = (p.citations || []).map(c =>
          `<span class="citation-chip">[${{esc(c.source_type)}}:${{esc(c.ref_id)}}]</span>`
        ).join("");

        const diffInfo = lastProposalDiffs[pid];
        let verdictHtml = "";
        if (p.status === "REJECTED_STALE_CONFLICT" || (diffInfo && diffInfo.status === "REJECTED_STALE_CONFLICT")) {{
          const diffs = (diffInfo && diffInfo.version_diff) || [];
          const diffStr = diffs.map(d => `${{d.object_id}}: captured v${{d.captured_version}} vs current v${{d.current_version}}`).join("; ");
          verdictHtml = `<div class="verdict-box verdict-conflict"><strong>REJECTED_STALE_CONFLICT:</strong> ${{esc(p.verdict_reason || "Optimistic concurrency version mismatch")}} ${{diffStr ? "(" + esc(diffStr) + ")" : ""}}</div>`;
        }} else if (p.status === "COMMITTED") {{
          verdictHtml = `<div class="verdict-box verdict-ok"><strong>COMMITTED</strong> by ${{esc(p.approved_by || p.proposed_by)}} at ${{esc(p.committed_at || p.as_of_tx)}}</div>`;
        }} else if (p.verdict_reason) {{
          verdictHtml = `<div class="verdict-box verdict-conflict">${{esc(p.status)}}: ${{esc(p.verdict_reason)}}</div>`;
        }}

        const actionsHtml = isPending ? `
          <div class="proposal-actions">
            <button class="btn btn-approve" type="button" onclick="handleApprove('${{esc(pid)}}')">Approve</button>
            <button class="btn btn-reject" type="button" onclick="handleReject('${{esc(pid)}}')">Reject</button>
            <button class="btn btn-conflict" type="button" onclick="handleSimulateConflict('${{esc(pid)}}')">Simulate Concurrent Tech Edit (Stale Conflict Test)</button>
          </div>` : "";

        return `<div class="proposal-card" data-proposal-id="${{esc(pid)}}">
          <div class="proposal-top">
            <div>
              ${{tierBadge(p.tier)}}
              <strong class="mono">${{esc(p.action_type)}}</strong>
              <span class="mono">-> ${{esc(p.target_object_id)}}</span>
            </div>
            <span class="badge ${{statusBadgeClass(p.status)}}">${{esc(p.status)}}</span>
          </div>
          <div class="proposal-meta">id=${{esc(pid)}} | run=${{esc(p.run_id)}} | as_of_valid=${{esc(p.as_of_valid)}}</div>
          <div>${{esc(p.rationale)}}</div>
          <div class="citation-list">${{capVers}} ${{cites}}</div>
          ${{verdictHtml}}
          ${{actionsHtml}}
        </div>`;
      }}).join("");
    }}

    async function handleApprove(proposalId) {{
      try {{
        const res = await apiJson("/api/proposals/" + encodeURIComponent(proposalId) + "/approve", {{
          method: "POST",
          body: JSON.stringify({{ approved_by: "supervisor_ui" }}),
        }});
        lastProposalDiffs[proposalId] = res;
        if (res.status === "COMMITTED") {{
          showToast("Proposal " + proposalId + " COMMITTED cleanly.", "ok");
        }} else if (res.status === "REJECTED_STALE_CONFLICT") {{
          showToast("OCC Guard Triggered: " + proposalId + " -> REJECTED_STALE_CONFLICT!", "conflict");
        }} else {{
          showToast("Proposal " + proposalId + " status: " + res.status, "warn");
        }}
        await refreshAll();
      }} catch (err) {{
        showToast("Approve failed: " + err.message, "conflict");
      }}
    }}

    async function handleReject(proposalId) {{
      try {{
        const res = await apiJson("/api/proposals/" + encodeURIComponent(proposalId) + "/reject", {{
          method: "POST",
          body: JSON.stringify({{ rejected_by: "supervisor_ui", reason: "Rejected by supervisor in Ops Inspector" }}),
        }});
        showToast("Proposal " + proposalId + " -> " + res.status, "warn");
        await refreshAll();
      }} catch (err) {{
        showToast("Reject failed: " + err.message, "conflict");
      }}
    }}

    async function handleSimulateConflict(proposalId) {{
      try {{
        const res = await apiJson("/api/proposals/" + encodeURIComponent(proposalId) + "/simulate-conflict", {{
          method: "POST",
          body: JSON.stringify({{ technician: "field_tech_shift_b" }}),
        }});
        showToast(res.message, "warn");
        await refreshAll();
      }} catch (err) {{
        showToast("Simulate conflict failed: " + err.message, "conflict");
      }}
    }}

    async function loadReplay() {{
      const runId = document.getElementById("replay-run-select").value || "latest";
      const data = await apiJson("/api/replay/" + encodeURIComponent(runId));
      const events = data.events || data.audit_events || [];
      const tbody = document.getElementById("replay-tbody");
      if (!events.length) {{
        tbody.innerHTML = '<tr><td colspan="5">No audit events recorded for run ' + esc(runId) + '.</td></tr>';
        return;
      }}
      tbody.innerHTML = events.map(ev => {{
        const detailSummary = JSON.stringify(ev.details || {{}}).slice(0, 140);
        return `<tr>
          <td class="mono">${{esc(ev.timestamp_tx)}}</td>
          <td class="mono">${{esc(ev.as_of_valid)}}</td>
          <td><span class="badge badge-type">${{esc(ev.event_type)}}</span></td>
          <td class="mono">${{esc(ev.actor)}}</td>
          <td class="mono">${{esc(detailSummary)}}</td>
        </tr>`;
      }}).join("");
    }}

    async function refreshAll() {{
      await loadOverview();
      await Promise.all([loadSubgraph(), loadForecast(), loadProposals(), loadReplay()]);
    }}

    document.getElementById("reload-all-btn").addEventListener("click", refreshAll);
    document.getElementById("subgraph-load-btn").addEventListener("click", loadSubgraph);
    document.getElementById("forecast-load-btn").addEventListener("click", loadForecast);
    document.getElementById("replay-load-btn").addEventListener("click", loadReplay);

    window.addEventListener("DOMContentLoaded", () => {{
      refreshAll().catch(err => showToast("Initial load error: " + err.message, "conflict"));
    }});
  </script>
</body>
</html>
"""


def create_inspector_server(
    app: OpsInspectorApp,
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    quiet: bool = True,
) -> ThreadingHTTPServer:
    """Create a ``ThreadingHTTPServer`` serving the Ops Inspector UI and JSON REST endpoints."""

    class _InspectorRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            if not quiet:
                super().log_message(format, *args)

        def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, payload: Any) -> None:
            raw = json.dumps(_to_jsonable(payload), indent=None, separators=(",", ":")).encode("utf-8")
            self._send_bytes(status, "application/json; charset=utf-8", raw)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            if not raw:
                return {}
            try:
                parsed = json.loads(raw.decode("utf-8"))
                return parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                return {}

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            try:
                if path in ("/", "/index.html"):
                    html = render_inspector_html(overview=app.get_overview())
                    self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", html.encode("utf-8"))
                    return

                if path == "/health":
                    self._send_json(HTTPStatus.OK, {"status": "ok", "version": __version__})
                    return

                if path == "/api/overview":
                    self._send_json(HTTPStatus.OK, app.get_overview())
                    return

                if path.startswith("/api/subgraph/"):
                    root_id = unquote(path[len("/api/subgraph/") :]).strip("/")
                    as_of_valid = _normalize_iso_qs(qs.get("as_of_valid", [None])[0])
                    as_of_tx = _normalize_iso_qs(qs.get("as_of_tx", [None])[0])
                    self._send_json(
                        HTTPStatus.OK,
                        app.get_subgraph(root_id, as_of_valid=as_of_valid, as_of_tx=as_of_tx),
                    )
                    return

                if path.startswith("/api/forecast/"):
                    asset_id = unquote(path[len("/api/forecast/") :]).strip("/")
                    lam_raw = qs.get("lambda", [None])[0]
                    risk_lambda = float(lam_raw) if lam_raw is not None else 0.5
                    self._send_json(HTTPStatus.OK, app.get_forecast(asset_id, risk_lambda=risk_lambda))
                    return

                if path == "/api/proposals":
                    self._send_json(HTTPStatus.OK, app.get_proposals())
                    return

                if path.startswith("/api/replay/"):
                    run_id = unquote(path[len("/api/replay/") :]).strip("/")
                    self._send_json(HTTPStatus.OK, app.get_replay(run_id))
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})
            except KeyError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            body = self._read_json_body()

            try:
                if path.startswith("/api/proposals/") and path.endswith("/approve"):
                    proposal_id = unquote(path[len("/api/proposals/") : -len("/approve")]).strip("/")
                    approved_by = str(body.get("approved_by", "supervisor_ui"))
                    res = app.approve_proposal(proposal_id, approved_by=approved_by)
                    self._send_json(HTTPStatus.OK, res)
                    return

                if path.startswith("/api/proposals/") and path.endswith("/reject"):
                    proposal_id = unquote(path[len("/api/proposals/") : -len("/reject")]).strip("/")
                    rejected_by = str(body.get("rejected_by", "supervisor_ui"))
                    reason = str(body.get("reason", "Rejected by supervisor in Ops Inspector"))
                    res = app.reject_proposal(proposal_id, rejected_by=rejected_by, reason=reason)
                    self._send_json(HTTPStatus.OK, res)
                    return

                if path.startswith("/api/proposals/") and path.endswith("/simulate-conflict"):
                    proposal_id = unquote(path[len("/api/proposals/") : -len("/simulate-conflict")]).strip("/")
                    technician = str(body.get("technician", "field_tech_shift_b"))
                    note = str(body.get("note", "Concurrent field technician inspection updated asset state"))
                    res = app.simulate_conflict(proposal_id, technician=technician, note=note)
                    self._send_json(HTTPStatus.OK, res)
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown POST endpoint: {path}"})
            except KeyError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    return _ReusableThreadingHTTPServer((host, port), _InspectorRequestHandler)
