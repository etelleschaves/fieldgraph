"""Exact HiGHS MILP fleet dispatch optimizer and honest episode-based policy backtester."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from time import perf_counter
from typing import Any

import numpy as np
from pydantic import BaseModel, Field
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from fieldgraph.types import (
    CounterfactualOption,
    DispatchAllocation,
    DispatchPlan,
    InterventionAction,
    TimeSlot,
    WorldForecast,
    parse_iso,
)

__all__ = [
    "AssetDecisionContext",
    "FleetConstraints",
    "solve_fleet_dispatch",
    "backtest_dispatch_policy",
    "default_context_from_forecast",
]

_ACTIVE_INTERVENTION_ACTIONS: tuple[InterventionAction, ...] = (
    InterventionAction.DERATE_LOAD_30PCT,
    InterventionAction.SWITCH_REDUNDANT_UNIT,
    InterventionAction.SCHEDULED_STOP_NOW,
)
_ACTIVE_INTERVENTION_SLOTS: tuple[TimeSlot, ...] = (
    TimeSlot.NOW,
    TimeSlot.SHIFT_CHANGE,
    TimeSlot.NEXT_PLANNED_WINDOW,
)
_REDUNDANCY_CHECK_SLOTS: tuple[TimeSlot, ...] = (
    TimeSlot.NOW,
    TimeSlot.SHIFT_CHANGE,
)
_OFFLINE_ACTIONS: frozenset[InterventionAction] = frozenset(
    {
        InterventionAction.SCHEDULED_STOP_NOW,
        InterventionAction.SWITCH_REDUNDANT_UNIT,
    }
)


def _default_planned_costs() -> dict[InterventionAction, float]:
    return {
        InterventionAction.CONTINUE_OPERATION: 0.0,
        InterventionAction.DERATE_LOAD_30PCT: 650.0,
        InterventionAction.SWITCH_REDUNDANT_UNIT: 1400.0,
        InterventionAction.SCHEDULED_STOP_NOW: 2600.0,
    }


def _default_slot_cost_multipliers() -> dict[TimeSlot, float]:
    return {
        TimeSlot.NOW: 1.25,
        TimeSlot.SHIFT_CHANGE: 1.0,
        TimeSlot.NEXT_PLANNED_WINDOW: 0.80,
        TimeSlot.DEFER: 0.0,
    }


def _default_slot_hazard_multipliers() -> dict[TimeSlot, float]:
    return {
        TimeSlot.NOW: 0.15,
        TimeSlot.SHIFT_CHANGE: 0.55,
        TimeSlot.NEXT_PLANNED_WINDOW: 0.85,
        TimeSlot.DEFER: 1.0,
    }


def _default_crew_required() -> dict[InterventionAction, int]:
    return {
        InterventionAction.CONTINUE_OPERATION: 0,
        InterventionAction.DERATE_LOAD_30PCT: 0,
        InterventionAction.SWITCH_REDUNDANT_UNIT: 1,
        InterventionAction.SCHEDULED_STOP_NOW: 2,
    }


def _default_crew_capacity_by_slot() -> dict[TimeSlot, int]:
    return {
        TimeSlot.NOW: 2,
        TimeSlot.SHIFT_CHANGE: 2,
        TimeSlot.NEXT_PLANNED_WINDOW: 3,
        TimeSlot.DEFER: 99,
    }


class AssetDecisionContext(BaseModel):
    """Per-asset economic, operational, and forecast inputs for MILP dispatch."""

    asset_id: str
    forecast: WorldForecast
    unplanned_outage_cost_usd: float = 18500.0
    planned_costs: dict[InterventionAction, float] = Field(default_factory=_default_planned_costs)
    slot_cost_multipliers: dict[TimeSlot, float] = Field(
        default_factory=_default_slot_cost_multipliers
    )
    slot_hazard_multipliers: dict[TimeSlot, float] = Field(
        default_factory=_default_slot_hazard_multipliers
    )
    crew_required: dict[InterventionAction, int] = Field(default_factory=_default_crew_required)
    parts_required: dict[InterventionAction, dict[str, int]] = Field(default_factory=dict)
    redundancy_group: str | None = None
    in_planned_outage: bool = False


class FleetConstraints(BaseModel):
    """Fleet-wide crew, inventory, redundancy, and conformal risk-aversion settings."""

    crew_capacity_by_slot: dict[TimeSlot, int] = Field(
        default_factory=_default_crew_capacity_by_slot
    )
    spare_part_stock: dict[str, int] = Field(default_factory=dict)
    min_active_per_redundancy_group: dict[str, int] = Field(default_factory=dict)
    risk_aversion_lambda: float = Field(default=0.5, ge=0.0, le=1.0)


def default_context_from_forecast(
    forecast: WorldForecast,
    unplanned_outage_cost_usd: float = 18500.0,
    redundancy_group: str | None = None,
    in_planned_outage: bool = False,
    parts_required: dict[InterventionAction, dict[str, int]] | None = None,
    crew_required: dict[InterventionAction, int] | None = None,
    planned_costs: dict[InterventionAction, float] | None = None,
) -> AssetDecisionContext:
    """Build a default AssetDecisionContext directly from a WorldForecast."""
    kwargs: dict[str, Any] = {
        "asset_id": forecast.asset_id,
        "forecast": forecast,
        "unplanned_outage_cost_usd": unplanned_outage_cost_usd,
        "redundancy_group": redundancy_group,
        "in_planned_outage": in_planned_outage,
    }
    if parts_required is not None:
        kwargs["parts_required"] = parts_required
    if crew_required is not None:
        kwargs["crew_required"] = crew_required
    if planned_costs is not None:
        kwargs["planned_costs"] = planned_costs
    return AssetDecisionContext(**kwargs)


@dataclass(frozen=True)
class _CandidateVar:
    asset_index: int
    asset_id: str
    action: InterventionAction
    slot: TimeSlot
    crew_required: int
    parts_required: dict[str, int]
    planned_cost_usd: float
    expected_outage_risk_usd: float
    total_risk_adjusted_cost_usd: float
    hazard_prob: float
    hazard_upper_bound: float


def _clip01(val: float) -> float:
    return float(min(1.0, max(0.0, val)))


def _extract_continue_hazards(
    cf_by_action: dict[InterventionAction, CounterfactualOption],
) -> tuple[float, float]:
    if InterventionAction.CONTINUE_OPERATION in cf_by_action:
        cf = cf_by_action[InterventionAction.CONTINUE_OPERATION]
        p_hat = _clip01(cf.hazard_prob)
        p_hi = max(p_hat, _clip01(cf.hazard_interval[1]))
        return p_hat, p_hi
    if cf_by_action:
        p_hat = _clip01(max(cf.hazard_prob for cf in cf_by_action.values()))
        p_hi = max(p_hat, _clip01(max(cf.hazard_interval[1] for cf in cf_by_action.values())))
        return p_hat, p_hi
    return 0.0, 0.0


def _evaluate_option(
    asset: AssetDecisionContext,
    asset_index: int,
    action: InterventionAction,
    slot: TimeSlot,
    risk_aversion_lambda: float,
    cf_by_action: dict[InterventionAction, CounterfactualOption],
    p_cont: float,
    p_cont_hi: float,
) -> _CandidateVar:
    base_cost = float(asset.planned_costs.get(action, 0.0))
    slot_mult = float(asset.slot_cost_multipliers.get(slot, 1.0))
    planned_cost = base_cost * slot_mult

    if asset.in_planned_outage:
        if action == InterventionAction.SCHEDULED_STOP_NOW:
            planned_cost *= 0.25
        hazard_prob = 0.0
        hazard_upper_bound = 0.0
        expected_outage_risk = 0.0
    else:
        if action == InterventionAction.CONTINUE_OPERATION:
            hazard_prob = p_cont
            hazard_upper_bound = p_cont_hi
        else:
            cf = cf_by_action[action]
            p_a = _clip01(cf.hazard_prob)
            p_a_hi = max(p_a, _clip01(cf.hazard_interval[1]))
            # Derate executes immediately via control/operator without crew mobilization delay
            # when scheduled NOW; waiting for later slots incurs pre-intervention continue exposure.
            if action == InterventionAction.DERATE_LOAD_30PCT and slot == TimeSlot.NOW:
                wait_frac = 0.0
            else:
                wait_frac = _clip01(float(asset.slot_hazard_multipliers.get(slot, 1.0)))
            hazard_prob = _clip01(wait_frac * p_cont + (1.0 - wait_frac) * p_a)
            hazard_upper_bound = max(
                hazard_prob,
                _clip01(wait_frac * p_cont_hi + (1.0 - wait_frac) * p_a_hi),
            )
        p_eff = (
            1.0 - risk_aversion_lambda
        ) * hazard_prob + risk_aversion_lambda * hazard_upper_bound
        expected_outage_risk = p_eff * float(asset.unplanned_outage_cost_usd)

    total_cost = planned_cost + expected_outage_risk
    crew = int(asset.crew_required.get(action, 0))
    parts = {
        sku: int(qty) for sku, qty in asset.parts_required.get(action, {}).items() if int(qty) > 0
    }

    return _CandidateVar(
        asset_index=asset_index,
        asset_id=asset.asset_id,
        action=action,
        slot=slot,
        crew_required=crew,
        parts_required=parts,
        planned_cost_usd=planned_cost,
        expected_outage_risk_usd=expected_outage_risk,
        total_risk_adjusted_cost_usd=total_cost,
        hazard_prob=hazard_prob,
        hazard_upper_bound=hazard_upper_bound,
    )


def _map_highs_status(status: int) -> str:
    if status == 0:
        return "optimal"
    if status == 1:
        return "iteration_or_time_limit"
    if status == 2:
        return "infeasible"
    if status == 3:
        return "unbounded"
    return f"solver_error_{status}"


def solve_fleet_dispatch(
    assets: list[AssetDecisionContext],
    constraints: FleetConstraints,
    as_of_valid: str,
) -> DispatchPlan:
    """Formulate and solve the exact fleet intervention & timing MILP using HiGHS."""
    t0 = perf_counter()
    lam = float(constraints.risk_aversion_lambda)

    if not assets:
        return DispatchPlan(
            as_of_valid=as_of_valid,
            solver_status="optimal",
            solve_ms=(perf_counter() - t0) * 1000.0,
            risk_aversion_lambda=lam,
            total_cost_usd=0.0,
            baseline_reactive_cost_usd=0.0,
            estimated_savings_usd=0.0,
            allocations=[],
            binding_constraints=[],
        )

    candidates: list[_CandidateVar] = []
    asset_var_ranges: list[tuple[int, int]] = []
    baseline_reactive_cost = 0.0

    for idx, asset in enumerate(assets):
        cf_by_action = {cf.action: cf for cf in asset.forecast.counterfactuals}
        p_cont, p_cont_hi = _extract_continue_hazards(cf_by_action)

        start_col = len(candidates)
        cont_var = _evaluate_option(
            asset=asset,
            asset_index=idx,
            action=InterventionAction.CONTINUE_OPERATION,
            slot=TimeSlot.DEFER,
            risk_aversion_lambda=lam,
            cf_by_action=cf_by_action,
            p_cont=p_cont,
            p_cont_hi=p_cont_hi,
        )
        candidates.append(cont_var)
        baseline_reactive_cost += cont_var.total_risk_adjusted_cost_usd

        for action in _ACTIVE_INTERVENTION_ACTIONS:
            if action not in cf_by_action:
                continue
            for slot in _ACTIVE_INTERVENTION_SLOTS:
                candidates.append(
                    _evaluate_option(
                        asset=asset,
                        asset_index=idx,
                        action=action,
                        slot=slot,
                        risk_aversion_lambda=lam,
                        cf_by_action=cf_by_action,
                        p_cont=p_cont,
                        p_cont_hi=p_cont_hi,
                    )
                )

        asset_var_ranges.append((start_col, len(candidates)))

    # Early feasibility checks for negative capacities or impossible redundancy targets.
    infeasible_reasons: list[str] = []
    for slot, cap in constraints.crew_capacity_by_slot.items():
        if cap < 0:
            infeasible_reasons.append(f"crew:{slot.value} (negative capacity {cap})")
    for sku, stock in constraints.spare_part_stock.items():
        if stock < 0:
            infeasible_reasons.append(f"spare_part:{sku} (negative stock {stock})")

    group_to_assets: dict[str, list[int]] = {}
    for idx, asset in enumerate(assets):
        if asset.redundancy_group is not None:
            group_to_assets.setdefault(asset.redundancy_group, []).append(idx)

    group_available: dict[str, list[int]] = {}
    for group, min_active in constraints.min_active_per_redundancy_group.items():
        members = group_to_assets.get(group, [])
        if not members:
            continue
        available = [i for i in members if not assets[i].in_planned_outage]
        group_available[group] = available
        if len(available) - min_active < 0:
            infeasible_reasons.append(
                f"redundancy_group:{group} (available {len(available)} < min_active {min_active})"
            )

    if infeasible_reasons:
        return DispatchPlan(
            as_of_valid=as_of_valid,
            solver_status="infeasible",
            solve_ms=(perf_counter() - t0) * 1000.0,
            risk_aversion_lambda=lam,
            total_cost_usd=baseline_reactive_cost,
            baseline_reactive_cost_usd=baseline_reactive_cost,
            estimated_savings_usd=0.0,
            allocations=[],
            binding_constraints=infeasible_reasons,
        )

    num_vars = len(candidates)
    c = np.array([v.total_risk_adjusted_cost_usd for v in candidates], dtype=np.float64)

    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    lbs: list[float] = []
    ubs: list[float] = []
    row_idx = 0

    # 1. Exactly one (action, slot) per asset.
    for start_col, end_col in asset_var_ranges:
        for col in range(start_col, end_col):
            rows.append(row_idx)
            cols.append(col)
            data.append(1.0)
        lbs.append(1.0)
        ubs.append(1.0)
        row_idx += 1

    # 2. Crew capacity per slot.
    slot_has_crew_demand: dict[TimeSlot, bool] = {}
    for slot in TimeSlot:
        if slot not in constraints.crew_capacity_by_slot:
            continue
        cap = constraints.crew_capacity_by_slot[slot]
        added = False
        for col, var in enumerate(candidates):
            if var.slot == slot and var.crew_required > 0:
                rows.append(row_idx)
                cols.append(col)
                data.append(float(var.crew_required))
                added = True
        slot_has_crew_demand[slot] = added
        if added:
            lbs.append(-np.inf)
            ubs.append(float(cap))
            row_idx += 1

    # 3. Spare part stock across the planning horizon.
    sku_has_demand: dict[str, bool] = {}
    for sku, stock in constraints.spare_part_stock.items():
        added = False
        for col, var in enumerate(candidates):
            qty = var.parts_required.get(sku, 0)
            if qty > 0:
                rows.append(row_idx)
                cols.append(col)
                data.append(float(qty))
                added = True
        sku_has_demand[sku] = added
        if added:
            lbs.append(-np.inf)
            ubs.append(float(stock))
            row_idx += 1

    # 4. Redundancy group uptime per active slot (NOW, SHIFT_CHANGE).
    group_slot_has_offline: dict[tuple[str, TimeSlot], bool] = {}
    for group, min_active in constraints.min_active_per_redundancy_group.items():
        available = group_available.get(group)
        if not available:
            continue
        available_set = set(available)
        max_offline = len(available) - min_active
        for slot in _REDUNDANCY_CHECK_SLOTS:
            added = False
            for col, var in enumerate(candidates):
                if (
                    var.asset_index in available_set
                    and var.slot == slot
                    and var.action in _OFFLINE_ACTIONS
                ):
                    rows.append(row_idx)
                    cols.append(col)
                    data.append(1.0)
                    added = True
            group_slot_has_offline[(group, slot)] = added
            if added:
                lbs.append(-np.inf)
                ubs.append(float(max_offline))
                row_idx += 1

    A = csc_matrix((data, (rows, cols)), shape=(row_idx, num_vars), dtype=np.float64)
    integrality = np.ones(num_vars, dtype=np.int8)
    bounds = Bounds(lb=np.zeros(num_vars, dtype=np.float64), ub=np.ones(num_vars, dtype=np.float64))
    linear_constraint = LinearConstraint(
        A,
        lb=np.array(lbs, dtype=np.float64),
        ub=np.array(ubs, dtype=np.float64),
    )

    res = milp(
        c=c,
        integrality=integrality,
        bounds=bounds,
        constraints=linear_constraint,
        options={"disp": False, "presolve": True},
    )
    solve_ms = (perf_counter() - t0) * 1000.0
    status_str = _map_highs_status(int(res.status))

    if not res.success or res.x is None:
        return DispatchPlan(
            as_of_valid=as_of_valid,
            solver_status=status_str,
            solve_ms=solve_ms,
            risk_aversion_lambda=lam,
            total_cost_usd=baseline_reactive_cost,
            baseline_reactive_cost_usd=baseline_reactive_cost,
            estimated_savings_usd=0.0,
            allocations=[],
            binding_constraints=[],
        )

    x_sol = res.x
    allocations: list[DispatchAllocation] = []
    total_cost = 0.0

    for start_col, end_col in asset_var_ranges:
        local_idx = int(np.argmax(x_sol[start_col:end_col]))
        chosen = candidates[start_col + local_idx]
        total_cost += chosen.total_risk_adjusted_cost_usd
        allocations.append(
            DispatchAllocation(
                asset_id=chosen.asset_id,
                action=chosen.action,
                time_slot=chosen.slot,
                crew_required=chosen.crew_required,
                parts_required=dict(chosen.parts_required),
                planned_cost_usd=chosen.planned_cost_usd,
                expected_outage_risk_usd=chosen.expected_outage_risk_usd,
                total_risk_adjusted_cost_usd=chosen.total_risk_adjusted_cost_usd,
                hazard_prob=chosen.hazard_prob,
                hazard_upper_bound=chosen.hazard_upper_bound,
            )
        )

    # Identify all binding constraints at 100% utilization.
    binding_constraints: list[str] = []

    for slot in TimeSlot:
        if slot not in constraints.crew_capacity_by_slot:
            continue
        cap = constraints.crew_capacity_by_slot[slot]
        used = sum(a.crew_required for a in allocations if a.time_slot == slot)
        if (cap > 0 and used >= cap) or (cap == 0 and slot_has_crew_demand.get(slot, False)):
            binding_constraints.append(f"crew:{slot.value} ({used}/{cap})")

    for sku, stock in constraints.spare_part_stock.items():
        used = sum(a.parts_required.get(sku, 0) for a in allocations)
        if (stock > 0 and used >= stock) or (stock == 0 and sku_has_demand.get(sku, False)):
            binding_constraints.append(f"spare_part:{sku} ({used}/{stock})")

    for group, min_active in constraints.min_active_per_redundancy_group.items():
        available = group_available.get(group)
        if not available:
            continue
        max_offline = len(available) - min_active
        for slot in _REDUNDANCY_CHECK_SLOTS:
            offline = sum(
                1
                for idx in available
                if allocations[idx].time_slot == slot and allocations[idx].action in _OFFLINE_ACTIONS
            )
            if (max_offline > 0 and offline >= max_offline) or (
                max_offline == 0 and group_slot_has_offline.get((group, slot), False)
            ):
                binding_constraints.append(
                    f"redundancy_group:{group}@{slot.value} "
                    f"(offline {offline}/{max_offline}, min_active={min_active})"
                )

    savings = baseline_reactive_cost - total_cost
    if abs(savings) < 1e-9:
        savings = 0.0

    return DispatchPlan(
        as_of_valid=as_of_valid,
        solver_status=status_str,
        solve_ms=solve_ms,
        risk_aversion_lambda=lam,
        total_cost_usd=total_cost,
        baseline_reactive_cost_usd=baseline_reactive_cost,
        estimated_savings_usd=savings,
        allocations=allocations,
        binding_constraints=binding_constraints,
    )


@dataclass
class _TimelineEntry:
    index: int
    asset_id: str
    timestamp: datetime
    as_of_valid: str
    forecast: WorldForecast
    failed_within_horizon: bool
    episode_id: int | None = None


def _build_episode_timeline(
    forecasts: list[WorldForecast],
    failed_flags: np.ndarray,
    cooldown_hours: float | None,
) -> tuple[list[_TimelineEntry], int]:
    """Sort windows per asset chronologically and assign non-overlapping failure episode IDs."""
    entries: list[_TimelineEntry] = [
        _TimelineEntry(
            index=i,
            asset_id=f.asset_id,
            timestamp=parse_iso(f.as_of_valid),
            as_of_valid=f.as_of_valid,
            forecast=f,
            failed_within_horizon=bool(failed_flags[i]),
        )
        for i, f in enumerate(forecasts)
    ]

    by_asset: dict[str, list[_TimelineEntry]] = {}
    for entry in entries:
        by_asset.setdefault(entry.asset_id, []).append(entry)

    next_episode_id = 0
    for asset_entries in by_asset.values():
        asset_entries.sort(key=lambda e: (e.timestamp, e.index))
        current_ep: int | None = None
        last_true_ts: datetime | None = None
        prev_was_true = False

        for entry in asset_entries:
            eff_cooldown = (
                float(cooldown_hours)
                if cooldown_hours is not None
                else float(entry.forecast.horizon_hours)
            )
            if entry.failed_within_horizon:
                within_cooldown = (
                    last_true_ts is not None
                    and (entry.timestamp - last_true_ts) <= timedelta(hours=eff_cooldown)
                )
                if current_ep is None or (not prev_was_true and not within_cooldown):
                    current_ep = next_episode_id
                    next_episode_id += 1
                entry.episode_id = current_ep
                last_true_ts = entry.timestamp
                prev_was_true = True
            else:
                prev_was_true = False

    entries.sort(key=lambda e: (e.timestamp, e.asset_id, e.index))
    return entries, next_episode_id


def _continue_hazard_prob(forecast: WorldForecast) -> float:
    cf_by_action = {cf.action: cf for cf in forecast.counterfactuals}
    p_cont, _ = _extract_continue_hazards(cf_by_action)
    return p_cont


def backtest_dispatch_policy(
    forecasts: list[WorldForecast],
    actual_failed_within_horizon: np.ndarray,
    unplanned_outage_cost_usd: float = 18500.0,
    risk_aversion_lambda: float = 0.5,
    *,
    constraints: FleetConstraints | None = None,
    cooldown_hours: float | None = None,
) -> dict[str, Any]:
    """Backtest realized dollar costs across reactive, fixed-threshold, and conformal MILP policies.

    Consecutive positive windows belonging to the same failure episode are grouped by
    episode/cooldown so neither unplanned failure costs nor intervention costs are ever
    double-counted.
    """
    failed_arr = np.asarray(actual_failed_within_horizon, dtype=bool)
    if len(forecasts) != len(failed_arr):
        raise ValueError(
            f"forecasts length ({len(forecasts)}) must match "
            f"actual_failed_within_horizon length ({len(failed_arr)})"
        )

    if len(forecasts) == 0:
        empty_policy = {
            "total_cost_usd": 0.0,
            "planned_cost_usd": 0.0,
            "unplanned_outage_cost_usd": 0.0,
            "interventions": 0,
            "prevented_episodes": 0,
            "unplanned_failures": 0,
            "false_alarms": 0,
            "savings_vs_reactive_usd": 0.0,
        }
        return {
            "num_windows": 0,
            "num_failure_episodes": 0,
            "unplanned_outage_cost_usd": float(unplanned_outage_cost_usd),
            "risk_aversion_lambda": float(risk_aversion_lambda),
            "reactive_only": dict(empty_policy),
            "fixed_threshold": dict(empty_policy),
            "conformal_milp": dict(empty_policy),
            "savings_milp_vs_reactive_usd": 0.0,
            "savings_milp_vs_threshold_usd": 0.0,
        }

    entries, num_episodes = _build_episode_timeline(
        forecasts=forecasts,
        failed_flags=failed_arr,
        cooldown_hours=cooldown_hours,
    )

    # 1. Reactive-only policy: pays full unplanned outage cost once per real failure episode.
    reactive_total = float(num_episodes) * float(unplanned_outage_cost_usd)
    reactive_metrics = {
        "total_cost_usd": reactive_total,
        "planned_cost_usd": 0.0,
        "unplanned_outage_cost_usd": reactive_total,
        "interventions": 0,
        "prevented_episodes": 0,
        "unplanned_failures": int(num_episodes),
        "false_alarms": 0,
        "savings_vs_reactive_usd": 0.0,
    }

    # 2. Fixed-threshold policy (intervene with immediate scheduled stop when hazard_prob >= 0.5).
    thresh_planned_cost = 0.0
    thresh_interventions = 0
    thresh_false_alarms = 0
    thresh_mitigated: set[int] = set()
    thresh_cooldown_until: dict[str, datetime] = {}

    default_stop_now_cost = (
        _default_planned_costs()[InterventionAction.SCHEDULED_STOP_NOW]
        * _default_slot_cost_multipliers()[TimeSlot.NOW]
    )

    for entry in entries:
        if entry.episode_id is not None and entry.episode_id in thresh_mitigated:
            continue
        cd_until = thresh_cooldown_until.get(entry.asset_id)
        if cd_until is not None and entry.timestamp < cd_until:
            continue

        if _continue_hazard_prob(entry.forecast) >= 0.5:
            thresh_interventions += 1
            thresh_planned_cost += default_stop_now_cost
            eff_cd = (
                float(cooldown_hours)
                if cooldown_hours is not None
                else float(entry.forecast.horizon_hours)
            )
            thresh_cooldown_until[entry.asset_id] = entry.timestamp + timedelta(hours=eff_cd)
            if entry.episode_id is not None:
                thresh_mitigated.add(entry.episode_id)
            else:
                thresh_false_alarms += 1

    thresh_unplanned_failures = num_episodes - len(thresh_mitigated)
    thresh_unplanned_cost = float(thresh_unplanned_failures) * float(unplanned_outage_cost_usd)
    thresh_total = thresh_planned_cost + thresh_unplanned_cost
    threshold_metrics = {
        "total_cost_usd": thresh_total,
        "planned_cost_usd": thresh_planned_cost,
        "unplanned_outage_cost_usd": thresh_unplanned_cost,
        "interventions": thresh_interventions,
        "prevented_episodes": len(thresh_mitigated),
        "unplanned_failures": thresh_unplanned_failures,
        "false_alarms": thresh_false_alarms,
        "savings_vs_reactive_usd": reactive_total - thresh_total,
    }

    # 3. Conformal MILP policy: runs solve_fleet_dispatch per timestamp across eligible assets.
    base_constraints = (
        constraints.model_copy(update={"risk_aversion_lambda": float(risk_aversion_lambda)})
        if constraints is not None
        else FleetConstraints(risk_aversion_lambda=float(risk_aversion_lambda))
    )

    milp_planned_cost = 0.0
    milp_residual_unplanned_cost = 0.0
    milp_interventions = 0
    milp_false_alarms = 0
    milp_mitigated: set[int] = set()
    milp_cooldown_until: dict[str, datetime] = {}

    # Group chronologically by exact timestamp so multi-asset fleets share fleet constraints.
    ts_groups: list[tuple[datetime, str, list[_TimelineEntry]]] = []
    for entry in entries:
        if ts_groups and ts_groups[-1][0] == entry.timestamp:
            ts_groups[-1][2].append(entry)
        else:
            ts_groups.append((entry.timestamp, entry.as_of_valid, [entry]))

    for ts, ts_iso, group_entries in ts_groups:
        eligible: list[_TimelineEntry] = []
        seen_assets: set[str] = set()
        for entry in group_entries:
            if entry.asset_id in seen_assets:
                continue
            if entry.episode_id is not None and entry.episode_id in milp_mitigated:
                continue
            cd_until = milp_cooldown_until.get(entry.asset_id)
            if cd_until is not None and ts < cd_until:
                continue
            eligible.append(entry)
            seen_assets.add(entry.asset_id)

        if not eligible:
            continue

        ctxs = [
            default_context_from_forecast(
                entry.forecast,
                unplanned_outage_cost_usd=float(unplanned_outage_cost_usd),
            )
            for entry in eligible
        ]
        plan = solve_fleet_dispatch(ctxs, base_constraints, as_of_valid=ts_iso)
        if plan.solver_status != "optimal" or len(plan.allocations) != len(eligible):
            continue

        for entry, alloc in zip(eligible, plan.allocations, strict=True):
            if alloc.action == InterventionAction.CONTINUE_OPERATION:
                continue

            milp_interventions += 1
            milp_planned_cost += alloc.planned_cost_usd
            eff_cd = (
                float(cooldown_hours)
                if cooldown_hours is not None
                else float(entry.forecast.horizon_hours)
            )
            milp_cooldown_until[entry.asset_id] = ts + timedelta(hours=eff_cd)

            if entry.episode_id is not None:
                milp_mitigated.add(entry.episode_id)
                if alloc.action == InterventionAction.DERATE_LOAD_30PCT:
                    # Derating reduces but does not eliminate failure risk on an active failure
                    # episode; charge honest residual conditional risk fraction.
                    p_cont = _continue_hazard_prob(entry.forecast)
                    residual_frac = _clip01(alloc.hazard_prob / max(p_cont, 1e-6))
                    milp_residual_unplanned_cost += residual_frac * float(unplanned_outage_cost_usd)
            else:
                milp_false_alarms += 1

    milp_missed_failures = num_episodes - len(milp_mitigated)
    milp_unplanned_cost = (
        float(milp_missed_failures) * float(unplanned_outage_cost_usd)
        + milp_residual_unplanned_cost
    )
    milp_total = milp_planned_cost + milp_unplanned_cost
    milp_metrics = {
        "total_cost_usd": milp_total,
        "planned_cost_usd": milp_planned_cost,
        "unplanned_outage_cost_usd": milp_unplanned_cost,
        "interventions": milp_interventions,
        "prevented_episodes": len(milp_mitigated),
        "unplanned_failures": milp_missed_failures,
        "false_alarms": milp_false_alarms,
        "savings_vs_reactive_usd": reactive_total - milp_total,
    }

    return {
        "num_windows": len(forecasts),
        "num_failure_episodes": num_episodes,
        "unplanned_outage_cost_usd": float(unplanned_outage_cost_usd),
        "risk_aversion_lambda": float(risk_aversion_lambda),
        "reactive_only": reactive_metrics,
        "fixed_threshold": threshold_metrics,
        "conformal_milp": milp_metrics,
        "savings_milp_vs_reactive_usd": reactive_total - milp_total,
        "savings_milp_vs_threshold_usd": thresh_total - milp_total,
    }
