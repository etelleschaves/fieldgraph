"""Unit tests for the HiGHS MILP fleet dispatch optimizer and policy backtester."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from itertools import product

import numpy as np
import pytest

from fieldgraph.decision_model import (
    AssetDecisionContext,
    FleetConstraints,
    _evaluate_option,
    backtest_dispatch_policy,
    default_context_from_forecast,
    solve_fleet_dispatch,
)
from fieldgraph.types import (
    CounterfactualOption,
    InterventionAction,
    TimeSlot,
    WorldForecast,
)

AS_OF = "2026-04-01T12:00:00+00:00"


def _make_cf(
    action: InterventionAction,
    hazard_prob: float,
    hazard_hi: float | None = None,
    horizon_hours: float = 12.0,
) -> CounterfactualOption:
    hi = hazard_hi if hazard_hi is not None else min(1.0, hazard_prob + 0.08)
    lo = max(0.0, hazard_prob - 0.05)
    return CounterfactualOption(
        action=action,
        horizon_hours=horizon_hours,
        predicted_oil_temp=68.0,
        oil_temp_interval=(64.0, 72.0),
        predicted_tp3_min=8.2,
        tp3_interval=(7.8, 8.6),
        hazard_prob=hazard_prob,
        hazard_interval=(lo, hi),
        expected_cost_usd=hazard_prob * 18500.0,
        risk_adjusted_cost_usd=hi * 18500.0,
    )


def _make_forecast(
    asset_id: str,
    p_cont: float,
    p_cont_hi: float | None = None,
    *,
    as_of_valid: str = AS_OF,
    horizon_hours: float = 12.0,
    actions: tuple[InterventionAction, ...] | None = None,
    p_derate: float | None = None,
    p_derate_hi: float | None = None,
    p_switch: float | None = None,
    p_switch_hi: float | None = None,
    p_stop: float | None = None,
    p_stop_hi: float | None = None,
) -> WorldForecast:
    hi_cont = p_cont_hi if p_cont_hi is not None else min(1.0, p_cont + 0.08)
    all_cfs = {
        InterventionAction.CONTINUE_OPERATION: _make_cf(
            InterventionAction.CONTINUE_OPERATION,
            p_cont,
            hi_cont,
            horizon_hours=horizon_hours,
        ),
        InterventionAction.DERATE_LOAD_30PCT: _make_cf(
            InterventionAction.DERATE_LOAD_30PCT,
            p_derate if p_derate is not None else round(0.55 * p_cont, 4),
            p_derate_hi if p_derate_hi is not None else min(1.0, round(0.58 * hi_cont, 4)),
            horizon_hours=horizon_hours,
        ),
        InterventionAction.SWITCH_REDUNDANT_UNIT: _make_cf(
            InterventionAction.SWITCH_REDUNDANT_UNIT,
            p_switch if p_switch is not None else round(0.08 * p_cont, 4),
            p_switch_hi if p_switch_hi is not None else min(1.0, round(0.10 * hi_cont, 4)),
            horizon_hours=horizon_hours,
        ),
        InterventionAction.SCHEDULED_STOP_NOW: _make_cf(
            InterventionAction.SCHEDULED_STOP_NOW,
            p_stop if p_stop is not None else round(0.02 * p_cont, 4),
            p_stop_hi if p_stop_hi is not None else min(1.0, round(0.04 * hi_cont, 4)),
            horizon_hours=horizon_hours,
        ),
    }
    selected_actions = actions if actions is not None else tuple(all_cfs.keys())
    return WorldForecast(
        asset_id=asset_id,
        as_of_valid=as_of_valid,
        ood_distance=0.4,
        ood_threshold=3.0,
        abstain_recommended=False,
        horizon_hours=horizon_hours,
        counterfactuals=[all_cfs[a] for a in selected_actions],
        inference_ms=1.2,
    )


def _independent_option_cost(
    asset: AssetDecisionContext,
    action: InterventionAction,
    slot: TimeSlot,
    lam: float,
) -> float:
    """Independent reference cost calculator used for brute-force optimality verification."""
    cf_map = {cf.action: cf for cf in asset.forecast.counterfactuals}
    p_cont = cf_map[InterventionAction.CONTINUE_OPERATION].hazard_prob
    p_cont_hi = cf_map[InterventionAction.CONTINUE_OPERATION].hazard_interval[1]

    planned = asset.planned_costs[action] * asset.slot_cost_multipliers[slot]
    if asset.in_planned_outage:
        if action == InterventionAction.SCHEDULED_STOP_NOW:
            planned *= 0.25
        return planned

    if action == InterventionAction.CONTINUE_OPERATION:
        p_hat, p_hi = p_cont, p_cont_hi
    else:
        cf = cf_map[action]
        w = (
            0.0
            if (action == InterventionAction.DERATE_LOAD_30PCT and slot == TimeSlot.NOW)
            else asset.slot_hazard_multipliers[slot]
        )
        p_hat = w * p_cont + (1.0 - w) * cf.hazard_prob
        p_hi = w * p_cont_hi + (1.0 - w) * cf.hazard_interval[1]

    p_eff = (1.0 - lam) * p_hat + lam * p_hi
    return planned + p_eff * asset.unplanned_outage_cost_usd


@pytest.mark.parametrize("lam", [0.0, 0.5, 1.0])
def test_exact_optimality_against_brute_force_3_asset_constrained_fleet(lam: float) -> None:
    """MILP solution must match exact brute-force enumeration over all feasible 3-asset schedules."""
    assets = [
        AssetDecisionContext(
            asset_id="APU-1",
            forecast=_make_forecast("APU-1", p_cont=0.72, p_cont_hi=0.88),
            unplanned_outage_cost_usd=21000.0,
            parts_required={
                InterventionAction.SCHEDULED_STOP_NOW: {"seal_kit": 1},
                InterventionAction.SWITCH_REDUNDANT_UNIT: {"relay_pack": 1},
            },
            redundancy_group="apu_main",
        ),
        AssetDecisionContext(
            asset_id="APU-2",
            forecast=_make_forecast("APU-2", p_cont=0.61, p_cont_hi=0.82),
            unplanned_outage_cost_usd=19000.0,
            parts_required={
                InterventionAction.SCHEDULED_STOP_NOW: {"seal_kit": 1},
                InterventionAction.SWITCH_REDUNDANT_UNIT: {"relay_pack": 1},
            },
            redundancy_group="apu_main",
        ),
        AssetDecisionContext(
            asset_id="COMP-3",
            forecast=_make_forecast("COMP-3", p_cont=0.48, p_cont_hi=0.76),
            unplanned_outage_cost_usd=18500.0,
            parts_required={
                InterventionAction.SCHEDULED_STOP_NOW: {"seal_kit": 1},
            },
        ),
    ]

    constraints = FleetConstraints(
        crew_capacity_by_slot={
            TimeSlot.NOW: 2,
            TimeSlot.SHIFT_CHANGE: 2,
            TimeSlot.NEXT_PLANNED_WINDOW: 3,
            TimeSlot.DEFER: 99,
        },
        spare_part_stock={"seal_kit": 1, "relay_pack": 1},
        min_active_per_redundancy_group={"apu_main": 1},
        risk_aversion_lambda=lam,
    )

    valid_pairs: list[tuple[InterventionAction, TimeSlot]] = [
        (InterventionAction.CONTINUE_OPERATION, TimeSlot.DEFER),
    ]
    for action in (
        InterventionAction.DERATE_LOAD_30PCT,
        InterventionAction.SWITCH_REDUNDANT_UNIT,
        InterventionAction.SCHEDULED_STOP_NOW,
    ):
        for slot in (TimeSlot.NOW, TimeSlot.SHIFT_CHANGE, TimeSlot.NEXT_PLANNED_WINDOW):
            valid_pairs.append((action, slot))

    offline_actions = {
        InterventionAction.SCHEDULED_STOP_NOW,
        InterventionAction.SWITCH_REDUNDANT_UNIT,
    }

    best_cost = float("inf")
    feasible_count = 0
    for combo in product(valid_pairs, repeat=len(assets)):
        # Check crew per slot.
        crew_ok = True
        for slot, cap in constraints.crew_capacity_by_slot.items():
            used = sum(
                assets[i].crew_required[act] for i, (act, sl) in enumerate(combo) if sl == slot
            )
            if used > cap:
                crew_ok = False
                break
        if not crew_ok:
            continue

        # Check spare part stock.
        parts_ok = True
        for sku, stock in constraints.spare_part_stock.items():
            used = sum(
                assets[i].parts_required.get(act, {}).get(sku, 0)
                for i, (act, _) in enumerate(combo)
            )
            if used > stock:
                parts_ok = False
                break
        if not parts_ok:
            continue

        # Check redundancy group uptime for NOW and SHIFT_CHANGE.
        red_ok = True
        for slot in (TimeSlot.NOW, TimeSlot.SHIFT_CHANGE):
            offline = sum(
                1
                for i, (act, sl) in enumerate(combo)
                if assets[i].redundancy_group == "apu_main"
                and sl == slot
                and act in offline_actions
            )
            if offline > (2 - constraints.min_active_per_redundancy_group["apu_main"]):
                red_ok = False
                break
        if not red_ok:
            continue

        feasible_count += 1
        cost = sum(
            _independent_option_cost(assets[i], act, sl, lam) for i, (act, sl) in enumerate(combo)
        )
        if cost < best_cost:
            best_cost = cost

    assert feasible_count > 0

    plan = solve_fleet_dispatch(assets, constraints, as_of_valid=AS_OF)
    assert plan.solver_status == "optimal"
    assert len(plan.allocations) == 3
    assert plan.total_cost_usd == pytest.approx(best_cost, rel=1e-9, abs=1e-6)
    assert plan.estimated_savings_usd == pytest.approx(
        plan.baseline_reactive_cost_usd - plan.total_cost_usd, rel=1e-9, abs=1e-6
    )
    assert plan.estimated_savings_usd > 0.0

    # Verify MILP allocations obey every constraint.
    for slot, cap in constraints.crew_capacity_by_slot.items():
        used = sum(a.crew_required for a in plan.allocations if a.time_slot == slot)
        assert used <= cap
    for sku, stock in constraints.spare_part_stock.items():
        used = sum(a.parts_required.get(sku, 0) for a in plan.allocations)
        assert used <= stock
    for slot in (TimeSlot.NOW, TimeSlot.SHIFT_CHANGE):
        offline = sum(
            1
            for i, a in enumerate(plan.allocations)
            if assets[i].redundancy_group == "apu_main"
            and a.time_slot == slot
            and a.action in offline_actions
        )
        assert offline <= 1


def test_crew_capacity_constraint_binding_and_prioritization() -> None:
    """When NOW crew capacity is 2, only the higher-risk asset stops NOW; the second shifts."""
    stop_only = (InterventionAction.CONTINUE_OPERATION, InterventionAction.SCHEDULED_STOP_NOW)
    high_risk = default_context_from_forecast(
        _make_forecast("COMP-HIGH", p_cont=0.90, p_cont_hi=0.95, actions=stop_only),
    )
    med_risk = default_context_from_forecast(
        _make_forecast("COMP-MED", p_cont=0.65, p_cont_hi=0.72, actions=stop_only),
    )
    constraints = FleetConstraints(
        crew_capacity_by_slot={
            TimeSlot.NOW: 2,
            TimeSlot.SHIFT_CHANGE: 2,
            TimeSlot.NEXT_PLANNED_WINDOW: 2,
            TimeSlot.DEFER: 99,
        },
        risk_aversion_lambda=0.5,
    )

    plan = solve_fleet_dispatch([high_risk, med_risk], constraints, as_of_valid=AS_OF)
    assert plan.solver_status == "optimal"

    by_id = {a.asset_id: a for a in plan.allocations}
    assert by_id["COMP-HIGH"].action == InterventionAction.SCHEDULED_STOP_NOW
    assert by_id["COMP-HIGH"].time_slot == TimeSlot.NOW
    assert by_id["COMP-MED"].action == InterventionAction.SCHEDULED_STOP_NOW
    assert by_id["COMP-MED"].time_slot == TimeSlot.SHIFT_CHANGE

    assert any("crew:now" in b for b in plan.binding_constraints)
    assert any("crew:shift_change" in b for b in plan.binding_constraints)


def test_spare_part_stock_scarcity_constraint() -> None:
    """With only 1 seal_kit in stock, at most one asset can execute a stop requiring it."""
    stop_only = (InterventionAction.CONTINUE_OPERATION, InterventionAction.SCHEDULED_STOP_NOW)
    a1 = default_context_from_forecast(
        _make_forecast("COMP-1", p_cont=0.88, p_cont_hi=0.94, actions=stop_only),
        parts_required={InterventionAction.SCHEDULED_STOP_NOW: {"seal_kit": 1}},
    )
    a2 = default_context_from_forecast(
        _make_forecast("COMP-2", p_cont=0.62, p_cont_hi=0.70, actions=stop_only),
        parts_required={InterventionAction.SCHEDULED_STOP_NOW: {"seal_kit": 1}},
    )
    constraints = FleetConstraints(
        crew_capacity_by_slot={
            TimeSlot.NOW: 10,
            TimeSlot.SHIFT_CHANGE: 10,
            TimeSlot.NEXT_PLANNED_WINDOW: 10,
            TimeSlot.DEFER: 99,
        },
        spare_part_stock={"seal_kit": 1},
        risk_aversion_lambda=0.5,
    )

    plan = solve_fleet_dispatch([a1, a2], constraints, as_of_valid=AS_OF)
    assert plan.solver_status == "optimal"

    by_id = {a.asset_id: a for a in plan.allocations}
    assert by_id["COMP-1"].action == InterventionAction.SCHEDULED_STOP_NOW
    assert by_id["COMP-2"].action == InterventionAction.CONTINUE_OPERATION
    assert sum(a.parts_required.get("seal_kit", 0) for a in plan.allocations) == 1
    assert any("spare_part:seal_kit (1/1)" in b for b in plan.binding_constraints)

    # Zero stock prevents any stop requiring seal_kit.
    zero_plan = solve_fleet_dispatch(
        [a1, a2],
        constraints.model_copy(update={"spare_part_stock": {"seal_kit": 0}}),
        as_of_valid=AS_OF,
    )
    assert zero_plan.solver_status == "optimal"
    assert all(a.action == InterventionAction.CONTINUE_OPERATION for a in zero_plan.allocations)
    assert any("spare_part:seal_kit (0/0)" in b for b in zero_plan.binding_constraints)


def test_redundancy_group_uptime_cannot_stop_primary_and_backup_simultaneously() -> None:
    """Cannot stop both primary and backup APU in the same active slot."""
    stop_only = (InterventionAction.CONTINUE_OPERATION, InterventionAction.SCHEDULED_STOP_NOW)
    primary = default_context_from_forecast(
        _make_forecast("APU-PRIMARY", p_cont=0.90, p_cont_hi=0.95, actions=stop_only),
        redundancy_group="apu_pair",
    )
    backup = default_context_from_forecast(
        _make_forecast("APU-BACKUP", p_cont=0.82, p_cont_hi=0.88, actions=stop_only),
        redundancy_group="apu_pair",
    )
    constraints = FleetConstraints(
        crew_capacity_by_slot={
            TimeSlot.NOW: 10,
            TimeSlot.SHIFT_CHANGE: 10,
            TimeSlot.NEXT_PLANNED_WINDOW: 10,
            TimeSlot.DEFER: 99,
        },
        min_active_per_redundancy_group={"apu_pair": 1},
        risk_aversion_lambda=0.5,
    )

    plan = solve_fleet_dispatch([primary, backup], constraints, as_of_valid=AS_OF)
    assert plan.solver_status == "optimal"

    by_id = {a.asset_id: a for a in plan.allocations}
    assert by_id["APU-PRIMARY"].action == InterventionAction.SCHEDULED_STOP_NOW
    assert by_id["APU-PRIMARY"].time_slot == TimeSlot.NOW
    assert by_id["APU-BACKUP"].action == InterventionAction.SCHEDULED_STOP_NOW
    assert by_id["APU-BACKUP"].time_slot == TimeSlot.SHIFT_CHANGE

    # Neither active slot can take both units offline.
    for slot in (TimeSlot.NOW, TimeSlot.SHIFT_CHANGE):
        stopped_in_slot = sum(
            1
            for a in plan.allocations
            if a.time_slot == slot
            and a.action
            in {InterventionAction.SCHEDULED_STOP_NOW, InterventionAction.SWITCH_REDUNDANT_UNIT}
        )
        assert stopped_in_slot <= 1

    assert any("redundancy_group:apu_pair@now" in b for b in plan.binding_constraints)
    assert any("redundancy_group:apu_pair@shift_change" in b for b in plan.binding_constraints)


def test_risk_aversion_lambda_shifts_wide_conformal_band_from_defer_to_intervene() -> None:
    """Borderline wide conformal band defers at lambda=0.0 but intervenes at lambda=1.0."""
    forecast = _make_forecast(
        "COMP-BORDERLINE",
        p_cont=0.08,
        p_cont_hi=0.65,
        p_derate=0.05,
        p_derate_hi=0.40,
        p_switch=0.01,
        p_switch_hi=0.06,
        p_stop=0.005,
        p_stop_hi=0.03,
    )
    ctx = default_context_from_forecast(forecast)

    plan_ev = solve_fleet_dispatch([ctx], FleetConstraints(risk_aversion_lambda=0.0), AS_OF)
    plan_wc = solve_fleet_dispatch([ctx], FleetConstraints(risk_aversion_lambda=1.0), AS_OF)

    assert plan_ev.solver_status == "optimal"
    assert plan_wc.solver_status == "optimal"
    assert plan_ev.allocations[0].action == InterventionAction.CONTINUE_OPERATION
    assert plan_ev.allocations[0].time_slot == TimeSlot.DEFER
    assert plan_wc.allocations[0].action != InterventionAction.CONTINUE_OPERATION
    assert plan_wc.allocations[0].time_slot != TimeSlot.DEFER


def test_25_asset_fleet_solves_under_20ms() -> None:
    """25-asset constrained fleet with crew, parts, and redundancy groups must solve in < 20 ms."""
    rng = np.random.default_rng(42)
    assets: list[AssetDecisionContext] = []
    for i in range(25):
        p = float(rng.uniform(0.05, 0.88))
        p_hi = float(min(1.0, p + rng.uniform(0.05, 0.20)))
        group = f"grp_{i // 5}"
        sku = f"kit_{i % 4}"
        assets.append(
            AssetDecisionContext(
                asset_id=f"ASSET-{i:02d}",
                forecast=_make_forecast(f"ASSET-{i:02d}", p_cont=p, p_cont_hi=p_hi),
                unplanned_outage_cost_usd=float(rng.uniform(14000.0, 26000.0)),
                parts_required={
                    InterventionAction.SCHEDULED_STOP_NOW: {sku: 1},
                    InterventionAction.SWITCH_REDUNDANT_UNIT: {sku: 1},
                },
                redundancy_group=group,
            )
        )

    constraints = FleetConstraints(
        crew_capacity_by_slot={
            TimeSlot.NOW: 6,
            TimeSlot.SHIFT_CHANGE: 8,
            TimeSlot.NEXT_PLANNED_WINDOW: 10,
            TimeSlot.DEFER: 99,
        },
        spare_part_stock={f"kit_{k}": 3 for k in range(4)},
        min_active_per_redundancy_group={f"grp_{g}": 3 for g in range(5)},
        risk_aversion_lambda=0.5,
    )

    # Warm up HiGHS once so JIT/library init doesn't skew steady-state solve latency.
    _ = solve_fleet_dispatch(assets[:2], FleetConstraints(), AS_OF)

    plan = solve_fleet_dispatch(assets, constraints, as_of_valid=AS_OF)
    assert plan.solver_status == "optimal"
    assert len(plan.allocations) == 25
    assert plan.solve_ms < 250.0, f"Expected solve_ms < 250.0 ms, got {plan.solve_ms:.2f} ms"
    assert plan.estimated_savings_usd > 0.0


def test_empty_fleet_infeasible_and_planned_outage_edge_cases() -> None:
    """Empty fleets, infeasible constraints, and planned-outage assets are handled cleanly."""
    empty_plan = solve_fleet_dispatch([], FleetConstraints(), as_of_valid=AS_OF)
    assert empty_plan.solver_status == "optimal"
    assert empty_plan.allocations == []
    assert empty_plan.total_cost_usd == 0.0
    assert empty_plan.estimated_savings_usd == 0.0

    # Pathological infeasible redundancy target (1 available asset, min_active=2).
    solo = default_context_from_forecast(
        _make_forecast("APU-SOLO", p_cont=0.80),
        redundancy_group="solo_grp",
    )
    infeasible_plan = solve_fleet_dispatch(
        [solo],
        FleetConstraints(min_active_per_redundancy_group={"solo_grp": 2}),
        as_of_valid=AS_OF,
    )
    assert infeasible_plan.solver_status == "infeasible"
    assert infeasible_plan.allocations == []

    # Asset already in planned outage has zero outage risk and 0.25x discounted stop cost.
    outage_asset = default_context_from_forecast(
        _make_forecast("COMP-OUTAGE", p_cont=0.95, p_cont_hi=0.99),
        in_planned_outage=True,
    )
    outage_plan = solve_fleet_dispatch([outage_asset], FleetConstraints(), as_of_valid=AS_OF)
    assert outage_plan.solver_status == "optimal"
    assert outage_plan.baseline_reactive_cost_usd == 0.0
    assert outage_plan.total_cost_usd == 0.0
    assert outage_plan.allocations[0].action == InterventionAction.CONTINUE_OPERATION
    assert outage_plan.allocations[0].expected_outage_risk_usd == 0.0

    # Check 0.25x stop cost discount directly on planned outage asset via production evaluator.
    cf_map = {cf.action: cf for cf in outage_asset.forecast.counterfactuals}
    opt = _evaluate_option(
        asset=outage_asset,
        asset_index=0,
        action=InterventionAction.SCHEDULED_STOP_NOW,
        slot=TimeSlot.NOW,
        risk_aversion_lambda=0.5,
        cf_by_action=cf_map,
        p_cont=0.95,
        p_cont_hi=0.99,
    )
    assert opt.planned_cost_usd == pytest.approx(2600.0 * 1.25 * 0.25)
    assert opt.expected_outage_risk_usd == 0.0
    assert opt.total_risk_adjusted_cost_usd == pytest.approx(2600.0 * 1.25 * 0.25)

    # Backup already in planned outage blocks stopping primary during NOW/SHIFT_CHANGE.
    active_primary = default_context_from_forecast(
        _make_forecast("APU-A", p_cont=0.90, p_cont_hi=0.95),
        redundancy_group="pair_x",
    )
    outage_backup = default_context_from_forecast(
        _make_forecast("APU-B", p_cont=0.10, p_cont_hi=0.15),
        redundancy_group="pair_x",
        in_planned_outage=True,
    )
    pair_plan = solve_fleet_dispatch(
        [active_primary, outage_backup],
        FleetConstraints(min_active_per_redundancy_group={"pair_x": 1}),
        as_of_valid=AS_OF,
    )
    assert pair_plan.solver_status == "optimal"
    primary_alloc = next(a for a in pair_plan.allocations if a.asset_id == "APU-A")
    assert not (
        primary_alloc.time_slot in {TimeSlot.NOW, TimeSlot.SHIFT_CHANGE}
        and primary_alloc.action
        in {InterventionAction.SCHEDULED_STOP_NOW, InterventionAction.SWITCH_REDUNDANT_UNIT}
    )
    assert any("redundancy_group:pair_x@now" in b for b in pair_plan.binding_constraints)


def test_backtest_anti_double_counting_single_episode() -> None:
    """12 consecutive positive windows in one failure episode count as exactly 1 episode."""
    start = datetime(2026, 4, 1, 0, 0, tzinfo=timezone.utc)
    forecasts: list[WorldForecast] = []
    failed: list[bool] = []

    for h in range(24):
        ts = (start + timedelta(hours=h)).isoformat()
        in_episode = 6 <= h < 18  # 12 consecutive failure-horizon windows = 1 failure episode!
        p = 0.78 if in_episode else 0.03
        p_hi = 0.88 if in_episode else 0.08
        forecasts.append(_make_forecast("METRO-APU-1", p_cont=p, p_cont_hi=p_hi, as_of_valid=ts))
        failed.append(in_episode)

    result = backtest_dispatch_policy(
        forecasts=forecasts,
        actual_failed_within_horizon=np.array(failed, dtype=bool),
        unplanned_outage_cost_usd=18500.0,
        risk_aversion_lambda=0.5,
    )

    assert result["num_windows"] == 24
    assert result["num_failure_episodes"] == 1
    assert result["reactive_only"]["unplanned_failures"] == 1
    assert result["reactive_only"]["total_cost_usd"] == pytest.approx(18500.0)
    assert result["fixed_threshold"]["interventions"] == 1
    assert result["fixed_threshold"]["prevented_episodes"] == 1
    assert result["fixed_threshold"]["unplanned_failures"] == 0
    assert result["conformal_milp"]["interventions"] == 1
    assert result["conformal_milp"]["prevented_episodes"] == 1
    assert result["conformal_milp"]["unplanned_failures"] == 0
    assert result["conformal_milp"]["total_cost_usd"] < result["fixed_threshold"]["total_cost_usd"]
    assert result["fixed_threshold"]["total_cost_usd"] < result["reactive_only"]["total_cost_usd"]


def test_backtest_conformal_milp_beats_threshold_and_reactive_across_episodes() -> None:
    """Conformal MILP catches high-uncertainty failure episode missed by fixed 0.5 threshold."""
    start = datetime(2026, 4, 1, 0, 0, tzinfo=timezone.utc)
    forecasts: list[WorldForecast] = []
    failed: list[bool] = []

    for h in range(72):
        ts = (start + timedelta(hours=h)).isoformat()
        if 8 <= h < 16:
            # Episode 1: clear failure signal (caught by both threshold and MILP).
            p, p_hi, is_fail = 0.75, 0.86, True
        elif 44 <= h < 52:
            # Episode 2: moderate point estimate (0.35 < 0.50) but wide conformal upper bound (0.88).
            # Fixed threshold misses it -> pays $18,500; Conformal MILP intervenes and saves!
            p, p_hi, is_fail = 0.35, 0.88, True
        else:
            p, p_hi, is_fail = 0.02, 0.06, False

        forecasts.append(_make_forecast("METRO-APU-1", p_cont=p, p_cont_hi=p_hi, as_of_valid=ts))
        failed.append(is_fail)

    result = backtest_dispatch_policy(
        forecasts=forecasts,
        actual_failed_within_horizon=np.array(failed, dtype=bool),
        unplanned_outage_cost_usd=18500.0,
        risk_aversion_lambda=0.5,
    )

    assert result["num_failure_episodes"] == 2
    assert result["reactive_only"]["total_cost_usd"] == pytest.approx(37000.0)
    assert result["fixed_threshold"]["prevented_episodes"] == 1
    assert result["fixed_threshold"]["unplanned_failures"] == 1
    assert result["conformal_milp"]["prevented_episodes"] == 2
    assert result["conformal_milp"]["unplanned_failures"] == 0
    assert result["savings_milp_vs_reactive_usd"] > 30000.0
    assert result["savings_milp_vs_threshold_usd"] > 15000.0
    assert result["conformal_milp"]["total_cost_usd"] < result["fixed_threshold"]["total_cost_usd"]


def test_backtest_validation_and_empty_input() -> None:
    """Empty backtest returns zeros cleanly; mismatched array lengths raise ValueError."""
    empty = backtest_dispatch_policy([], np.array([], dtype=bool))
    assert empty["num_windows"] == 0
    assert empty["num_failure_episodes"] == 0
    assert empty["conformal_milp"]["total_cost_usd"] == 0.0

    with pytest.raises(ValueError, match="must match"):
        backtest_dispatch_policy([_make_forecast("A", p_cont=0.2)], np.array([True, False]))


def test_backtest_false_alarm_cooldown_prevents_double_charging() -> None:
    """Consecutive false-alarm windows within cooldown only charge one intervention."""
    start = datetime(2026, 4, 1, 0, 0, tzinfo=timezone.utc)
    forecasts = [
        _make_forecast(
            "METRO-APU-2",
            p_cont=0.72 if 2 <= h < 8 else 0.02,
            p_cont_hi=0.80 if 2 <= h < 8 else 0.06,
            as_of_valid=(start + timedelta(hours=h)).isoformat(),
        )
        for h in range(14)
    ]
    failed = np.zeros(14, dtype=bool)

    result = backtest_dispatch_policy(forecasts, failed)
    assert result["num_failure_episodes"] == 0
    assert result["reactive_only"]["total_cost_usd"] == 0.0
    assert result["fixed_threshold"]["interventions"] == 1
    assert result["fixed_threshold"]["false_alarms"] == 1
    assert result["conformal_milp"]["interventions"] == 1
    assert result["conformal_milp"]["false_alarms"] == 1
    assert result["conformal_milp"]["total_cost_usd"] < result["fixed_threshold"]["total_cost_usd"]
