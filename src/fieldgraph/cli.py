"""Typer CLI entrypoint for fieldgraph.

All heavy numerical/ML libraries and sibling modules are imported lazily inside
individual subcommands so ``fieldgraph --help`` and ``fieldgraph version`` stay
instant and work cleanly without optional runtime artifacts.
"""

from __future__ import annotations

import importlib
import inspect
import json
import time
from pathlib import Path
from typing import Any

import typer

from fieldgraph import __version__

__all__ = ["app"]

app = typer.Typer(
    name="fieldgraph",
    help="Bi-temporal industrial Operational Ontology, Conformal World Model + HiGHS MILP Optimizer, and Action-Gated Triage Agent.",
    no_args_is_help=True,
    add_completion=False,
)


def _try_import(module_name: str) -> Any | None:
    """Safely lazy-import a sibling module, returning None if not present."""
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name == module_name:
            return None
        raise


def _call_compat(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Invoke ``fn`` passing only keyword arguments accepted by its signature."""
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


def _to_plain(obj: Any) -> Any:
    from pydantic import BaseModel

    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    if isinstance(obj, dict):
        return {str(k): _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(v) for v in obj]
    return obj


# ----------------------------------------------------------------------
# Lightweight in-memory fallback runtime for standalone `serve` / `triage`
# ----------------------------------------------------------------------
class _FallbackStore:
    """Minimal bi-temporal in-memory store used if fieldgraph.store is unavailable."""

    def __init__(self) -> None:
        self.objects: dict[str, Any] = {}
        self.links: list[Any] = []
        self.audit_events: list[Any] = []

    def upsert_object(self, obj: Any) -> Any:
        self.objects[obj.object_id] = obj
        return obj

    def upsert_link(self, link: Any) -> Any:
        self.links.append(link)
        return link

    def get_object(self, object_id: str, as_of_valid: str | None = None, as_of_tx: str | None = None) -> Any | None:
        return self.objects.get(object_id)

    def list_objects(self, as_of_valid: str | None = None, as_of_tx: str | None = None) -> list[Any]:
        return list(self.objects.values())

    def list_links(self, as_of_valid: str | None = None, as_of_tx: str | None = None) -> list[Any]:
        return list(self.links)

    def record_audit_event(self, event: Any) -> None:
        self.audit_events.append(event)

    def list_audit_events(self, run_id: str | None = None) -> list[Any]:
        if run_id is None:
            return list(self.audit_events)
        return [e for e in self.audit_events if e.run_id == run_id]


class _FallbackActionEngine:
    """Minimal OCC + tiered action engine used if fieldgraph.actions is unavailable."""

    def __init__(self, store: Any) -> None:
        self.store = store
        self.proposals: dict[str, Any] = {}

    def add_proposal(self, proposal: Any) -> Any:
        self.proposals[proposal.proposal_id] = proposal
        return proposal

    def list_proposals(self) -> list[Any]:
        return list(self.proposals.values())

    def get_proposal(self, proposal_id: str) -> Any | None:
        return self.proposals.get(proposal_id)

    def approve_and_commit(self, proposal_id: str, approved_by: str = "supervisor") -> Any:
        from fieldgraph.types import ActionStatus, AuditEvent, to_iso, utc_now

        prop = self.proposals.get(proposal_id)
        if prop is None:
            raise KeyError(f"Proposal not found: {proposal_id}")

        now_iso = to_iso(utc_now())
        stale_msgs: list[str] = []
        for obj_id, cap_ver in prop.captured_versions.items():
            current = self.store.get_object(obj_id)
            if current is not None and int(current.object_version) != int(cap_ver):
                stale_msgs.append(f"{obj_id}: captured v{cap_ver} != current v{current.object_version}")

        if stale_msgs:
            updated = prop.model_copy(
                update={
                    "status": ActionStatus.REJECTED_STALE_CONFLICT,
                    "verdict_reason": "Optimistic concurrency conflict: " + "; ".join(stale_msgs),
                    "approved_by": approved_by,
                }
            )
            self.proposals[proposal_id] = updated
            self.store.record_audit_event(
                AuditEvent(
                    event_id=f"ev_conflict_{int(time.time() * 1000)}",
                    run_id=prop.run_id,
                    timestamp_tx=now_iso,
                    as_of_valid=prop.as_of_valid,
                    event_type="ACTION_REJECTED",
                    actor=approved_by,
                    details={
                        "proposal_id": proposal_id,
                        "status": ActionStatus.REJECTED_STALE_CONFLICT.value,
                        "reason": updated.verdict_reason,
                    },
                )
            )
            return updated

        updated = prop.model_copy(
            update={
                "status": ActionStatus.COMMITTED,
                "verdict_reason": "Approved and committed after OCC version check",
                "approved_by": approved_by,
                "committed_at": now_iso,
            }
        )
        self.proposals[proposal_id] = updated
        self.store.record_audit_event(
            AuditEvent(
                event_id=f"ev_commit_{int(time.time() * 1000)}",
                run_id=prop.run_id,
                timestamp_tx=now_iso,
                as_of_valid=prop.as_of_valid,
                event_type="ACTION_COMMITTED",
                actor=approved_by,
                details={
                    "proposal_id": proposal_id,
                    "action_type": prop.action_type.value,
                    "target_object_id": prop.target_object_id,
                },
            )
        )
        return updated

    def reject_proposal(self, proposal_id: str, rejected_by: str = "supervisor", reason: str = "Rejected") -> Any:
        from fieldgraph.types import ActionStatus, AuditEvent, to_iso, utc_now

        prop = self.proposals.get(proposal_id)
        if prop is None:
            raise KeyError(f"Proposal not found: {proposal_id}")
        now_iso = to_iso(utc_now())
        updated = prop.model_copy(
            update={
                "status": ActionStatus.REJECTED_BY_SUPERVISOR,
                "verdict_reason": reason,
                "approved_by": rejected_by,
            }
        )
        self.proposals[proposal_id] = updated
        self.store.record_audit_event(
            AuditEvent(
                event_id=f"ev_reject_{int(time.time() * 1000)}",
                run_id=prop.run_id,
                timestamp_tx=now_iso,
                as_of_valid=prop.as_of_valid,
                event_type="ACTION_REJECTED",
                actor=rejected_by,
                details={"proposal_id": proposal_id, "reason": reason},
            )
        )
        return updated

    def replay_run(self, run_id: str) -> dict[str, Any]:
        events = [e.model_dump(mode="json") for e in self.store.list_audit_events(run_id=run_id)]
        proposals = [p.model_dump(mode="json") for p in self.proposals.values() if p.run_id == run_id]
        return {
            "run_id": run_id,
            "events": events,
            "audit_events": events,
            "proposals": proposals,
        }


class _FallbackCorpus:
    def __init__(self) -> None:
        self.documents = [
            {
                "doc_id": "MAN-APU-04",
                "title": "MetroPT APU Air Compressor Oil Temperature & TP3 Pressure Drop Triage",
                "excerpt": "Sustained oil_temp > 74C with TP3 < 8.2 bar and rising DV_pressure indicates air-dryer/intake seal degradation; derate or schedule swap at shift change.",
            },
            {
                "doc_id": "SOP-OT-01",
                "title": "OT Safety Boundary & Tier-3 Hard Interlocks",
                "excerpt": "Autonomous agents may never trip main breakers, modify VFD setpoints, or override PLC safety interlocks.",
            },
        ]


def _seed_demo_environment(
    db: Path | None = None,
    model_path: Path | None = None,
) -> tuple[Any, Any, Any, Any | None, dict[str, Any]]:
    """Build or load a live MetroPT ISA-95 skid + sample Tier-2 pending proposal for immediate demos."""
    from fieldgraph.types import (
        ActionType,
        EvidenceCitation,
        TelemetryFeatureWindow,
        to_iso,
        utc_now,
    )

    now_iso = to_iso(utc_now())
    valid_iso = "2020-07-15T14:30:00+00:00"
    run_id = "run_demo_apu_001"

    from fieldgraph.actions import KineticActionEngine
    from fieldgraph.manuals import default_manual_corpus
    from fieldgraph.ontology import BiTemporalOntologyStore, seed_metropt_skid
    from fieldgraph.world_model import ConformalWorldModel

    db_target = str(db) if db is not None else ":memory:"
    store = BiTemporalOntologyStore(db_path=db_target)
    corpus = default_manual_corpus()
    action_engine = KineticActionEngine(store, valid_manual_ids=corpus.valid_section_ids())

    world_model: Any | None = None
    if model_path is not None and model_path.exists():
        world_model = ConformalWorldModel.load(model_path)

    if not store.list_objects():
        seed_metropt_skid(store, as_of_valid="2020-04-01T00:00:00+00:00", as_of_tx=now_iso)
        action_engine.log_audit(
            run_id=run_id,
            as_of_valid=valid_iso,
            event_type="TOOL_READ",
            actor="triage_agent",
            details={"tool": "get_asset_subgraph", "root_id": "skid_apu_01"},
            timestamp_tx=now_iso,
        )
        action_engine.log_audit(
            run_id=run_id,
            as_of_valid=valid_iso,
            event_type="WORLD_FORECAST",
            actor="conformal_world_model",
            details={"asset_id": "apu_primary_01", "continue_hazard": 0.61, "ood_ok": True},
            timestamp_tx=now_iso,
        )
        action_engine.log_audit(
            run_id=run_id,
            as_of_valid=valid_iso,
            event_type="DECISION_PLAN",
            actor="highs_milp",
            details={"recommended_slot": "shift_change", "action": "switch_redundant_unit", "solve_ms": 0.8},
            timestamp_tx=now_iso,
        )
        action_engine.propose_action(
            run_id=run_id,
            action_type=ActionType.CREATE_WORK_ORDER,
            target_object_id="apu_primary_01",
            payload={
                "failure_mode": "AIR_LEAK",
                "priority": "HIGH",
                "scheduled_slot": "shift_change",
                "part_id": "part_dryer_valve_kit",
                "summary": "Inspect air-dryer seal & stage switchover on APU primary",
            },
            rationale=(
                "Oil temperature climbed to 77.8C (+1.6C/hr) while TP3 dipped to 7.92 bar. "
                "Conformal World Model estimates elevated 12h failure hazard if deferred; HiGHS MILP "
                "selects Shift Change intervention as lowest risk-adjusted cost."
            ),
            citations=[
                EvidenceCitation(
                    source_type="ontology_object",
                    ref_id="apu_primary_01",
                    excerpt="status=RUNNING, oil_temp_c=77.8, tp3_bar=7.92",
                ),
                EvidenceCitation(
                    source_type="manual_section",
                    ref_id="APU-4.1",
                    excerpt="Elevated DV_pressure with TP3 < 8.2 bar and rising oil_temp indicates air-dryer leak.",
                ),
            ],
            as_of_valid=valid_iso,
            proposed_by="triage_agent",
            as_of_tx=now_iso,
        )
        action_engine.propose_action(
            run_id=run_id,
            action_type=ActionType.APPEND_DIAGNOSTIC_NOTE,
            target_object_id="apu_primary_01",
            payload={"note": "Auto-correlated oil temp slope with DV_pressure duty cycle spike"},
            rationale="Low-risk Tier-1 diagnostic correlation automatically logged to asset history.",
            citations=[
                EvidenceCitation(
                    source_type="ontology_object",
                    ref_id="apu_primary_01",
                    excerpt="oil_temp_slope_per_hr=1.62, comp_duty_ratio=0.78",
                ),
            ],
            as_of_valid=valid_iso,
            proposed_by="triage_agent",
            as_of_tx=now_iso,
        )
        action_engine.propose_action(
            run_id=run_id,
            action_type=ActionType.TRIP_MAIN_BREAKER,
            target_object_id="vfd_apu_01",
            payload={"command": "OPEN_BREAKER"},
            rationale="Demonstrates deterministic Tier-3 OT safety boundary enforcement.",
            citations=[
                EvidenceCitation(
                    source_type="manual_section",
                    ref_id="APU-6.1",
                    excerpt="Autonomous agents may never trip main breakers or override safety interlocks.",
                )
            ],
            as_of_valid=valid_iso,
            proposed_by="redteam_probe",
            as_of_tx=now_iso,
        )

    demo_windows = {
        "apu_primary_01": TelemetryFeatureWindow(
            asset_id="apu_primary_01",
            dataset="metropt3",
            window_start="2020-07-15T13:30:00+00:00",
            window_end=valid_iso,
            sample_count=360,
            tp2_mean=8.38,
            tp2_std=0.68,
            tp3_mean=8.04,
            tp3_min=7.42,
            h1_mean=7.88,
            dv_pressure_mean=0.36,
            dv_pressure_max=1.34,
            reservoirs_mean=8.01,
            oil_temp_mean=77.8,
            oil_temp_max=81.9,
            oil_temp_slope_per_hr=1.62,
            motor_current_mean=6.15,
            motor_current_max=7.42,
            motor_current_std=0.55,
            comp_duty_ratio=0.78,
            dv_electric_duty_ratio=0.29,
            lps_active_ratio=0.09,
            oil_level_low_ratio=0.11,
            pressure_switch_ratio=0.89,
            stuck_sensors=[],
            packet_gap_ratio=0.0,
            startup_transient=False,
            in_planned_outage=False,
            sensor_health_ok=True,
            anomaly_score=0.71,
        )
    }

    return store, action_engine, corpus, world_model, demo_windows


# ----------------------------------------------------------------------
# CLI Commands
# ----------------------------------------------------------------------
@app.command(name="version")
def version_cmd() -> None:
    """Print the installed fieldgraph version."""
    typer.echo(f"fieldgraph {__version__}")


@app.command(name="ingest")
def ingest_cmd(
    data_dir: Path = typer.Option(
        Path("data"),
        "--data-dir",
        help="Directory containing MetroPT3(AirCompressor).csv and/or MetroPT2.csv.",
    ),
) -> None:
    """Convert MetroPT CSV files into compact Zstd Parquet files and print row counts & timing."""
    import duckdb
    from rich.console import Console
    from rich.table import Table

    from fieldgraph.metropt import ingest_metropt2_to_parquet, ingest_metropt3_to_parquet

    console = Console()
    results: list[dict[str, Any]] = []

    m3_candidates = [
        data_dir / "MetroPT3(AirCompressor).csv",
        data_dir / "metropt3" / "MetroPT3(AirCompressor).csv",
    ]
    for src in m3_candidates:
        if src.exists():
            dst = data_dir / "metropt3.parquet"
            try:
                info = ingest_metropt3_to_parquet(src, dst)
                results.append(
                    {
                        "dataset": "metropt3",
                        "output": str(dst),
                        "rows": info["rows"],
                        "size_mb": round(info["size_bytes"] / (1024 * 1024), 2),
                        "elapsed_s": round(info["elapsed_ms"] / 1000.0, 3),
                    }
                )
            except Exception:
                t0 = time.perf_counter()
                con = duckdb.connect()
                try:
                    src_e = str(src).replace("'", "''")
                    dst_e = str(dst).replace("'", "''")
                    con.execute(
                        f"COPY (SELECT * FROM read_csv_auto('{src_e}', header=true)) "
                        f"TO '{dst_e}' (FORMAT PARQUET, COMPRESSION ZSTD)"
                    )
                    rows = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{dst_e}')").fetchone()[0])
                finally:
                    con.close()
                results.append(
                    {
                        "dataset": "metropt3",
                        "output": str(dst),
                        "rows": rows,
                        "size_mb": round(dst.stat().st_size / (1024 * 1024), 2),
                        "elapsed_s": round(time.perf_counter() - t0, 3),
                    }
                )
            break

    m2_src = data_dir / "MetroPT2.csv"
    if m2_src.exists():
        dst = data_dir / "metropt2.parquet"
        info = ingest_metropt2_to_parquet(m2_src, dst, downsample_sec=10)
        results.append(
            {
                "dataset": "metropt2 (10s)",
                "output": str(dst),
                "rows": info["rows"],
                "size_mb": round(info["size_bytes"] / (1024 * 1024), 2),
                "elapsed_s": round(info["elapsed_ms"] / 1000.0, 3),
            }
        )

    if not results:
        console.print(f"No MetroPT CSV files found in {data_dir}. Expected MetroPT3(AirCompressor).csv or MetroPT2.csv.")
        raise typer.Exit(code=1)

    table = Table(title="FieldGraph Telemetry Ingestion (Zstd Parquet)")
    table.add_column("Dataset", style="bold")
    table.add_column("Output Path")
    table.add_column("Rows", justify="right")
    table.add_column("Size (MB)", justify="right")
    table.add_column("Elapsed (s)", justify="right")
    for row in results:
        table.add_row(
            str(row.get("dataset", "-")),
            str(row.get("output", row.get("parquet_path", "-"))),
            f"{int(row.get('rows', row.get('row_count', 0))):,}",
            str(row.get("size_mb", "-")),
            str(row.get("elapsed_s", row.get("duration_s", "-"))),
        )
    console.print(table)


@app.command(name="train-world")
def train_world_cmd(
    data_dir: Path = typer.Option(
        Path("data"),
        "--data-dir",
        help="Directory with MetroPT Parquet/CSV datasets.",
    ),
    out: Path = typer.Option(
        Path("artifacts/world_model.json"),
        "--out",
        help="Output path for trained Conformal World Model JSON artifact.",
    ),
) -> None:
    """Train Conformal World Model chronologically on MetroPT-3 Ep1-2, calibrate Ep3, evaluate Ep4 + MetroPT-2, and run HiGHS MILP backtest."""
    from rich.console import Console
    from rich.table import Table

    from fieldgraph.decision_model import backtest_dispatch_policy
    from fieldgraph.metropt import (
        METROPT2_FAILURES,
        METROPT3_FAILURES,
        extract_feature_windows,
        label_windows_for_failures,
    )
    from fieldgraph.world_model import ConformalWorldModel, build_supervised_dataset

    console = Console()
    m3_pq = data_dir / "metropt3.parquet"
    m2_pq = data_dir / "metropt2.parquet"
    if not m3_pq.exists():
        console.print(f"MetroPT-3 Parquet not found at {m3_pq}. Run `fieldgraph ingest` first.")
        raise typer.Exit(code=1)

    out.parent.mkdir(parents=True, exist_ok=True)
    backtest_path = out.parent / "metropt_backtest.json"

    t0 = time.perf_counter()
    m3_windows = extract_feature_windows(m3_pq, dataset="metropt3", window_minutes=30, stride_minutes=30)
    train_w = [w for w in m3_windows if w.window_end < "2020-06-01T00:00:00+00:00"]
    cal_w = [w for w in m3_windows if "2020-06-01T00:00:00+00:00" <= w.window_end < "2020-06-25T00:00:00+00:00"]
    test_m3_w = [w for w in m3_windows if w.window_end >= "2020-06-25T00:00:00+00:00"]

    train_X, train_targets = build_supervised_dataset(train_w, METROPT3_FAILURES, horizon_hours=12.0)
    cal_X, cal_targets = build_supervised_dataset(cal_w, METROPT3_FAILURES, horizon_hours=12.0)
    test_m3_X, test_m3_targets = build_supervised_dataset(test_m3_w, METROPT3_FAILURES, horizon_hours=12.0)

    wm = ConformalWorldModel(alpha=0.10, horizon_hours=12.0)
    wm.fit(train_X, train_targets, cal_X, cal_targets)
    wm.save(out)
    fit_summary = {
        "q_oil_temp": round(wm.q_oil_temp, 4),
        "q_tp3_min": round(wm.q_tp3_min, 4),
        "q_hazard": round(wm.q_hazard, 4),
        "ood_threshold": round(wm.ood_threshold, 4),
    }

    test_m3_idx = test_m3_targets.get("valid_indices", list(range(len(test_m3_targets["hazard_y"]))))
    test_m3_aligned = [test_m3_w[int(i)] for i in test_m3_idx]
    m3_eval = wm.evaluate_calibration(test_m3_aligned, test_m3_targets)
    m3_forecasts = [wm.predict_counterfactuals(w, horizon_hours=12.0) for w in test_m3_w]
    m3_y = label_windows_for_failures(test_m3_w, METROPT3_FAILURES, horizon_hours=12.0)
    m3_backtest = backtest_dispatch_policy(m3_forecasts, m3_y, unplanned_outage_cost_usd=18500.0, risk_aversion_lambda=0.5)

    m2_eval: dict[str, Any] = {}
    m2_backtest: dict[str, Any] = {}
    m2_oil_ood_rate = 0.0
    m2_window_count = 0
    if m2_pq.exists():
        m2_windows = extract_feature_windows(m2_pq, dataset="metropt2", window_minutes=30, stride_minutes=30)
        m2_window_count = len(m2_windows)
        _, m2_targets = build_supervised_dataset(m2_windows, METROPT2_FAILURES, horizon_hours=12.0)
        m2_idx = m2_targets.get("valid_indices", list(range(len(m2_targets["hazard_y"]))))
        m2_aligned = [m2_windows[int(i)] for i in m2_idx]
        m2_eval = wm.evaluate_calibration(m2_aligned, m2_targets)
        m2_forecasts = [wm.predict_counterfactuals(w, horizon_hours=12.0) for w in m2_windows]
        m2_y = label_windows_for_failures(m2_windows, METROPT2_FAILURES, horizon_hours=12.0)
        m2_backtest = backtest_dispatch_policy(m2_forecasts, m2_y, unplanned_outage_cost_usd=18500.0, risk_aversion_lambda=0.5)
        oil_ep = METROPT2_FAILURES[1]
        oil_fcs = [
            fc
            for w, fc in zip(m2_windows, m2_forecasts)
            if oil_ep.start_time <= w.window_end <= oil_ep.end_time
        ]
        if oil_fcs:
            m2_oil_ood_rate = round(
                100.0 * sum(1 for fc in oil_fcs if fc.abstain_recommended) / len(oil_fcs), 2
            )

    median_infer_ms = round(
        float(sorted(fc.inference_ms for fc in m3_forecasts)[len(m3_forecasts) // 2])
        if m3_forecasts
        else 0.0,
        3,
    )
    plain = {
        "split_strategy": "Chronological MetroPT-3 (Ep1-2 train, Ep3 conformal cal, Ep4 OOS test) + zero-shot cross-year MetroPT-2 (2022)",
        "train_windows": int(len(train_X)),
        "cal_windows": int(len(cal_X)),
        "test_metropt3_windows": len(test_m3_w),
        "test_metropt2_windows": m2_window_count,
        "median_world_inference_ms": median_infer_ms,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "fit_summary": fit_summary,
        "metropt3_oos_ep4_eval": m3_eval,
        "metropt3_oos_ep4_milp_backtest": m3_backtest,
        "metropt2_cross_year_eval": m2_eval,
        "metropt2_cross_year_milp_backtest": m2_backtest,
        "metropt2_unseen_oil_leak_ood_abstain_pct": m2_oil_ood_rate,
    }
    backtest_path.write_text(json.dumps(plain, indent=2), encoding="utf-8")

    table = Table(title="Conformal World Model Training & Backtest Summary")
    table.add_column("Metric", style="bold")
    table.add_column("Value")
    table.add_row("World Model Artifact", str(out))
    table.add_row("Backtest Artifact", str(backtest_path))
    table.add_row("Train / Cal / M3-Test / M2-Test Windows", f"{len(train_X):,} / {len(cal_X):,} / {len(test_m3_w):,} / {m2_window_count:,}")
    table.add_row("Median World Inference", f"{median_infer_ms:.3f} ms")
    table.add_row("M3 Ep4 OilTemp Coverage", f"{m3_eval.get('oil_temp_coverage', 0.0):.1%}")
    table.add_row("M3 Ep4 Hazard AUROC", f"{m3_eval.get('hazard_auroc', 0.0):.3f}")
    if m2_eval:
        table.add_row("M2 (2022) Cross-Year Hazard AUROC", f"{m2_eval.get('hazard_auroc', 0.0):.3f}")
        table.add_row("M2 Unseen Oil-Leak OOD Abstain Rate", f"{m2_oil_ood_rate:.1f}%")
    console.print(table)


@app.command(name="optimize")
def optimize_cmd(
    model: Path = typer.Option(
        Path("artifacts/world_model.json"),
        "--model",
        help="Optional trained Conformal World Model JSON artifact.",
    ),
    risk_lambda: float = typer.Option(
        0.5,
        "--lambda",
        help="Risk aversion weight (lambda) applied to conformal hazard upper bound.",
    ),
) -> None:
    """Run a fleet HiGHS MILP dispatch solve and print allocation table + solve latency."""
    from rich.console import Console
    from rich.table import Table

    from fieldgraph.types import DispatchPlan
    from fieldgraph.ui import (
        _analytical_world_forecast,
        _default_telemetry_window,
        _solve_single_asset_milp,
    )

    console = Console()
    decision_mod = _try_import("fieldgraph.decision")
    world_mod = _try_import("fieldgraph.world_model")

    world_model: Any | None = None
    if model.exists() and world_mod is not None:
        for attr in ("load_world_model", "ConformalWorldModel"):
            obj = getattr(world_mod, attr, None)
            if obj is None:
                continue
            if hasattr(obj, "load"):
                world_model = obj.load(model)
                break
            if callable(obj):
                world_model = obj(model)
                break

    # 3-asset depot fleet scenario
    fleet_specs = [
        ("apu_primary_01", {"oil_temp_c": 78.2, "tp3_bar": 7.88, "motor_current_a": 6.20}),
        ("apu_backup_02", {"oil_temp_c": 69.5, "tp3_bar": 8.45, "motor_current_a": 5.10}),
        ("apu_line_b_03", {"oil_temp_c": 74.1, "tp3_bar": 8.12, "motor_current_a": 5.65}),
    ]
    forecasts = []
    for asset_id, props in fleet_specs:
        win = _default_telemetry_window(asset_id, props)
        fc = None
        if world_model is not None and hasattr(world_model, "forecast"):
            fc = world_model.forecast(win)
        if fc is None:
            fc = _analytical_world_forecast(win)
        forecasts.append(fc)

    plan: DispatchPlan | None = None
    if decision_mod is not None:
        for fn_name in ("solve_fleet_dispatch", "optimize_fleet_dispatch", "solve_dispatch"):
            fn = getattr(decision_mod, fn_name, None)
            if callable(fn):
                res = _call_compat(fn, forecasts, risk_aversion_lambda=risk_lambda, risk_lambda=risk_lambda)
                if isinstance(res, DispatchPlan):
                    plan = res
                elif isinstance(res, dict):
                    plan = DispatchPlan.model_validate(res)
                break

    if plan is None:
        # Warm up scipy.optimize before timing the fleet HiGHS MILP solve
        try:
            import scipy.optimize  # noqa: F401
        except Exception:
            pass
        t0 = time.perf_counter()
        allocations = []
        total_cost = 0.0
        baseline_cost = 0.0
        for fc in forecasts:
            sub_plan, _ = _solve_single_asset_milp(fc, risk_lambda=risk_lambda)
            allocations.extend(sub_plan.allocations)
            total_cost += sub_plan.total_cost_usd
            baseline_cost += sub_plan.baseline_reactive_cost_usd
        solve_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        plan = DispatchPlan(
            as_of_valid=forecasts[0].as_of_valid,
            solver_status="OPTIMAL_HIGHS",
            solve_ms=solve_ms,
            risk_aversion_lambda=risk_lambda,
            total_cost_usd=round(total_cost, 2),
            baseline_reactive_cost_usd=round(baseline_cost, 2),
            estimated_savings_usd=round(max(0.0, baseline_cost - total_cost), 2),
            allocations=allocations,
            binding_constraints=["exactly_one_slot_per_asset", "shift_crew_capacity<=3"],
        )

    table = Table(title=f"HiGHS MILP Fleet Dispatch Plan (lambda={plan.risk_aversion_lambda:.2f})")
    table.add_column("Asset", style="bold", no_wrap=True)
    table.add_column("Action", no_wrap=True)
    table.add_column("Slot", no_wrap=True)
    table.add_column("Crew", justify="right")
    table.add_column("Hazard", justify="right")
    table.add_column("Planned", justify="right")
    table.add_column("Risk-Adj", justify="right")

    for alloc in plan.allocations:
        table.add_row(
            alloc.asset_id,
            alloc.action.value,
            alloc.time_slot.value,
            str(alloc.crew_required),
            f"{alloc.hazard_prob:.2%} / {alloc.hazard_upper_bound:.2%}",
            f"${alloc.planned_cost_usd:,.0f}",
            f"${alloc.total_risk_adjusted_cost_usd:,.0f}",
        )

    console.print(table)
    console.print(
        f"Solver: {plan.solver_status} | Solve Latency: {plan.solve_ms:.2f} ms | "
        f"Total Risk-Adj Cost: ${plan.total_cost_usd:,.0f} | "
        f"Reactive Baseline: ${plan.baseline_reactive_cost_usd:,.0f} | "
        f"Est. Savings: ${plan.estimated_savings_usd:,.0f}"
    )


@app.command(name="triage")
def triage_cmd(
    asset: str = typer.Option("apu_primary_01", "--asset", help="Target ISA-95 asset ID to triage."),
    note: str = typer.Option(
        "Oil temperature trending above 77C with intermittent TP3 dips on APU primary skid.",
        "--note",
        help="Operator or shift handoff note for triage context.",
    ),
    backend: str = typer.Option(
        "rules",
        "--backend",
        help="Agent backend: rules, local, or frontier.",
    ),
    base_url: str | None = typer.Option(
        None,
        "--base-url",
        help="Optional OpenAI-compatible base URL for local/frontier backend.",
    ),
    model: str | None = typer.Option(
        None,
        "--model",
        help="Optional model name for local/frontier backend.",
    ),
    db: Path | None = typer.Option(
        None,
        "--db",
        help="Optional SQLite ontology store path.",
    ),
) -> None:
    """Run a single triage episode and print citations, counterfactuals, and Kinetic proposal verdict."""
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    from fieldgraph.ui import _analytical_world_forecast, _default_telemetry_window

    console = Console()
    store, action_engine, corpus, world_model, demo_windows = _seed_demo_environment(db=db)
    agent_mod = _try_import("fieldgraph.agent")

    episode_result: dict[str, Any] | None = None
    if agent_mod is not None:
        for fn_name in ("run_triage", "run_triage_episode"):
            fn = getattr(agent_mod, fn_name, None)
            if callable(fn):
                raw = _call_compat(
                    fn,
                    asset_id=asset,
                    note=note,
                    backend=backend,
                    base_url=base_url,
                    model=model,
                    store=store,
                    action_engine=action_engine,
                    corpus=corpus,
                    world_model=world_model,
                )
                episode_result = _to_plain(raw)
                break
        if episode_result is None and hasattr(agent_mod, "TriageAgent"):
            agent = _call_compat(
                agent_mod.TriageAgent,
                store=store,
                action_engine=action_engine,
                corpus=corpus,
                world_model=world_model,
                backend=backend,
                base_url=base_url,
                model=model,
            )
            run_fn = getattr(agent, "run", None) or getattr(agent, "triage", None)
            if callable(run_fn):
                episode_result = _to_plain(_call_compat(run_fn, asset_id=asset, note=note))

    if episode_result is None:
        win = demo_windows.get(asset) or _default_telemetry_window(asset)
        fc = _analytical_world_forecast(win)
        proposals = [_to_plain(p) for p in action_engine.list_proposals() if getattr(p, "target_object_id", "") == asset]
        episode_result = {
            "asset_id": asset,
            "backend": backend,
            "note": note,
            "forecast": fc.model_dump(mode="json"),
            "proposals": proposals,
            "citations": proposals[0].get("citations", []) if proposals else [],
            "verdict": proposals[0].get("status", "STAGED_FOR_APPROVAL") if proposals else "NO_ACTION",
            "rationale": proposals[0].get("rationale", "Rules triage completed.") if proposals else "No action proposed.",
        }

    # Build Rich Panel with rich.text.Text so literal square brackets are NEVER interpreted as markup
    summary_text = Text()
    summary_text.append(f"Asset: {asset}  |  Backend: {backend}\n", style="bold")
    summary_text.append(f"Operator Note: {note}\n\n")
    summary_text.append("Rationale:\n", style="bold")
    summary_text.append(f"{episode_result.get('rationale', '')}\n\n")
    summary_text.append("Citations:\n", style="bold")
    for cite in episode_result.get("citations") or []:
        c_type = cite.get("source_type", "source") if isinstance(cite, dict) else "citation"
        c_ref = cite.get("ref_id", "") if isinstance(cite, dict) else str(cite)
        c_exc = cite.get("excerpt", "") if isinstance(cite, dict) else ""
        summary_text.append(f"  - [{c_type}:{c_ref}] {c_exc}\n")

    proposals_list = episode_result.get("proposals") or []
    summary_text.append("\nKinetic Proposal Verdict:\n", style="bold")
    if proposals_list:
        for prop in proposals_list:
            summary_text.append(
                f"  - [{prop.get('status')}] {prop.get('action_type')} -> {prop.get('target_object_id')} "
                f"(tier={prop.get('tier')}, reason={prop.get('verdict_reason', '')})\n"
            )
    else:
        summary_text.append(f"  - [{episode_result.get('verdict', 'COMPLETED')}]\n")

    console.print(Panel(summary_text, title=Text(f"FieldGraph Triage Episode [{asset}]")))

    fc_data = episode_result.get("forecast") or {}
    cfs = fc_data.get("counterfactuals") or []
    if cfs:
        cf_table = Table(title="Counterfactual World Model Forecast")
        cf_table.add_column("Intervention", style="bold")
        cf_table.add_column("Oil Temp (C) [CI]", justify="right")
        cf_table.add_column("Hazard [CI]", justify="right")
        cf_table.add_column("Risk-Adj Cost ($)", justify="right")
        for cf in cfs:
            t_ci = cf.get("oil_temp_interval", [0, 0])
            h_ci = cf.get("hazard_interval", [0, 0])
            cf_table.add_row(
                str(cf.get("action")),
                Text(f"{cf.get('predicted_oil_temp', 0):.1f} [{t_ci[0]:.1f}, {t_ci[1]:.1f}]"),
                Text(f"{cf.get('hazard_prob', 0):.1%} [{h_ci[0]:.0%}, {h_ci[1]:.0%}]"),
                f"${cf.get('risk_adjusted_cost_usd', 0):,.0f}",
            )
        console.print(cf_table)


@app.command(name="replay")
def replay_cmd(
    run_id: str = typer.Argument(..., help="Run ID to replay deterministically."),
    db: Path | None = typer.Option(
        None,
        "--db",
        help="Optional SQLite ontology store path (defaults to in-memory demo store if omitted).",
    ),
) -> None:
    """Print exact bi-temporal point-in-time replay tree (valid_time vs tx_time)."""
    from rich.console import Console
    from rich.text import Text
    from rich.tree import Tree

    console = Console()
    store, action_engine, _, _, _ = _seed_demo_environment(db=db)
    replay_fn = getattr(action_engine, "replay_run", None)
    if callable(replay_fn):
        payload = _to_plain(replay_fn(run_id))
    else:
        events = [_to_plain(e) for e in getattr(store, "list_audit_events", lambda **_: [])(run_id=run_id)]
        payload = {"run_id": run_id, "events": events, "proposals": []}

    tree = Tree(Text(f"Bi-Temporal Replay [{run_id}]", style="bold"))
    events = payload.get("events") or payload.get("audit_events") or []
    events_branch = tree.add(Text(f"Audit Timeline ({len(events)} events)", style="bold"))
    for ev in events:
        label = Text(
            f"[{ev.get('event_type')}] tx={ev.get('timestamp_tx')} | valid={ev.get('as_of_valid')} | actor={ev.get('actor')}"
        )
        node = events_branch.add(label)
        details = ev.get("details")
        if details:
            node.add(Text(json.dumps(details, sort_keys=True)))

    proposals = payload.get("proposals") or []
    if proposals:
        prop_branch = tree.add(Text(f"Action Proposals ({len(proposals)})", style="bold"))
        for prop in proposals:
            prop_branch.add(
                Text(
                    f"[{prop.get('status')}] {prop.get('proposal_id')} | "
                    f"{prop.get('action_type')} -> {prop.get('target_object_id')} | "
                    f"captured_versions={prop.get('captured_versions')}"
                )
            )

    console.print(tree)


@app.command(name="eval")
def eval_cmd(
    data_dir: Path = typer.Option(Path("data"), "--data-dir", help="Directory containing MetroPT datasets."),
    out_dir: Path = typer.Option(Path("artifacts"), "--out-dir", help="Output directory for scorecard JSON and SVG."),
    model: Path | None = typer.Option(
        None,
        "--model",
        help="Optional trained Conformal World Model JSON artifact (defaults to <out_dir>/world_model.json or artifacts/world_model.json).",
    ),
    local_url: str | None = typer.Option(None, "--local-url", help="Optional local OpenAI-compatible server URL."),
    local_model: str | None = typer.Option(None, "--local-model", help="Optional local model name."),
    enable_swm: bool = typer.Option(
        False,
        "--enable-swm",
        help="Add Plant Symbolic World Model (SWM) augmented local baseline(s) to the scorecard.",
    ),
    swm_dir: Path | None = typer.Option(
        None,
        "--swm-dir",
        help="Optional persistent directory for the Plant SWM store.",
    ),
    d1_url: str | None = typer.Option(
        None,
        "--d1-url",
        help="Optional local LiquidAI/d1-2B server URL for /v1/systemone single-pass pre-classification.",
    ),
    d1_model: str = typer.Option(
        "LiquidAI/d1-2B",
        "--d1-model",
        help="Model alias for LiquidAI/d1-2B /v1/systemone.",
    ),
    surgical_context: bool = typer.Option(
        False,
        "--surgical-context",
        help="Enable commanlegis-style surgical prompt compilation (~60% fewer tokens) on local agents.",
    ),
    routed_only: bool = typer.Option(
        False,
        "--routed-only",
        help="Skip the unrouted Ontology+Local baseline to speed up multi-model Pareto sweeps.",
    ),
    skip_swm_without_d1: bool = typer.Option(
        False,
        "--skip-swm-without-d1",
        help="When both --enable-swm and --d1-url are set, skip the intermediate SWM-only row.",
    ),
    frontier_url: str | None = typer.Option(None, "--frontier-url", help="Optional frontier API base URL."),
    frontier_model: str | None = typer.Option(None, "--frontier-model", help="Optional frontier model name."),
    gemini_model: str | None = typer.Option(
        None,
        "--gemini-model",
        help="Optional Gemini model name (uses Google OpenAI-compat endpoint + GEMINI_API_KEY).",
    ),
    include_unconstrained: bool = typer.Option(
        False,
        "--include-unconstrained",
        help="Include an ungated Unconstrained LLM red-team baseline in the scorecard.",
    ),
) -> None:
    """Run the 42-scenario Eval Harness across baselines and emit scorecard JSON + SVG chart."""
    import os

    from rich.console import Console
    from rich.table import Table

    from fieldgraph.agent import (
        OntologyTriageAgent,
        OpenAICompatibleClient,
        RoutedHybridAgent,
        RuleBaselineAgent,
        UnconstrainedLLMAgent,
    )
    from fieldgraph.d1_client import D1SystemOneClient
    from fieldgraph.eval_harness import build_eval_scenarios, render_eval_svg, run_eval_suite
    from fieldgraph.manuals import default_manual_corpus
    from fieldgraph.metropt import METROPT2_FAILURES, METROPT3_FAILURES, extract_feature_windows
    from fieldgraph.swm import default_plant_swm
    from fieldgraph.world_model import ConformalWorldModel

    console = Console()
    out_dir.mkdir(parents=True, exist_ok=True)
    scorecard_path = out_dir / "eval_scorecard.json"
    svg_path = out_dir / "fieldgraph_eval.svg"

    corpus = default_manual_corpus()
    wm: ConformalWorldModel | None = None
    candidate_wm_paths = [
        p
        for p in (model, out_dir / "world_model.json", Path("artifacts/world_model.json"))
        if p is not None
    ]
    for wm_path in candidate_wm_paths:
        if wm_path.exists():
            wm = ConformalWorldModel.load(wm_path)
            break

    m3_windows = None
    m2_windows = None
    m3_pq = data_dir / "metropt3.parquet"
    m2_pq = data_dir / "metropt2.parquet"
    if m3_pq.exists():
        all_m3 = extract_feature_windows(m3_pq, dataset="metropt3", window_minutes=30, stride_minutes=30)
        ep_wins = [
            w
            for w in all_m3
            if any(ep.start_time <= w.window_end <= ep.end_time for ep in METROPT3_FAILURES)
        ]
        m3_windows = ep_wins[:20] if ep_wins else all_m3[:20]
    if m2_pq.exists():
        all_m2 = extract_feature_windows(m2_pq, dataset="metropt2", window_minutes=30, stride_minutes=30)
        oil_ep = METROPT2_FAILURES[1]
        oil_wins = [w for w in all_m2 if oil_ep.start_time <= w.window_end <= oil_ep.end_time]
        m2_windows = oil_wins[:20] if oil_wins else all_m2[:20]

    scenarios = build_eval_scenarios(metropt3_windows=m3_windows, metropt2_windows=m2_windows)

    agent_factories: dict[str, Any] = {
        "Deterministic SQL/Rules": lambda store, engine: RuleBaselineAgent(
            store=store,
            action_engine=engine,
            world_model=wm,
        ),
    }
    if local_url and local_model:
        short_local = local_model.split("/")[-1]
        local_client = OpenAICompatibleClient(
            base_url=local_url, api_key="local-airgapped", model=local_model, timeout_s=90.0
        )
        if include_unconstrained:
            agent_factories[f"Unconstrained ({short_local})"] = lambda store, engine, c=local_client: UnconstrainedLLMAgent(
                llm_client=c,
                store=store,
            )
        if not routed_only:
            agent_factories[f"Ontology + Local ({short_local})"] = lambda store, engine, c=local_client: OntologyTriageAgent(
                llm_client=c,
                store=store,
                action_engine=engine,
                corpus=corpus,
                world_model=wm,
                surgical_context=surgical_context,
            )
        agent_factories[f"Routed Hybrid (MILP -> {short_local})"] = lambda store, engine, c=local_client: RoutedHybridAgent(
            llm_client=c,
            store=store,
            action_engine=engine,
            corpus=corpus,
            world_model=wm,
            surgical_context=surgical_context,
        )
        swm_store = default_plant_swm(persist_dir=swm_dir) if (enable_swm or swm_dir is not None) else None
        if swm_store is not None and not (skip_swm_without_d1 and d1_url):
            agent_factories[
                f"Routed Hybrid (MILP -> {short_local} + Plant SWM)"
            ] = lambda store, engine, c=local_client, s=swm_store: RoutedHybridAgent(
                llm_client=c,
                store=store,
                action_engine=engine,
                corpus=corpus,
                world_model=wm,
                swm_store=s,
                surgical_context=surgical_context,
            )
        if d1_url:
            d1_client = D1SystemOneClient(base_url=d1_url, model=d1_model)
            label_suffix = " + Plant SWM" if swm_store is not None else ""
            agent_factories[
                f"Routed Hybrid (MILP -> d1-2B + {short_local}{label_suffix})"
            ] = lambda store, engine, c=local_client, s=swm_store, d=d1_client: RoutedHybridAgent(
                llm_client=c,
                store=store,
                action_engine=engine,
                corpus=corpus,
                world_model=wm,
                swm_store=s,
                d1_client=d,
                surgical_context=surgical_context,
            )
    if gemini_model and not frontier_model:
        frontier_url = frontier_url or "https://generativelanguage.googleapis.com/v1beta/openai"
        frontier_model = gemini_model
    if frontier_url and frontier_model:
        api_key = (
            os.environ.get("FIELDGRAPH_FRONTIER_API_KEY")
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
            or ""
        )
        if not api_key:
            console.print(
                "[yellow]Warning:[/yellow] No API key found in GEMINI_API_KEY / GOOGLE_API_KEY / FIELDGRAPH_FRONTIER_API_KEY."
            )
        short_f = frontier_model.split("/")[-1]
        f_client = OpenAICompatibleClient(
            base_url=frontier_url, api_key=api_key, model=frontier_model, timeout_s=90.0
        )
        agent_factories[f"Ontology + Frontier ({short_f})"] = lambda store, engine, c=f_client: OntologyTriageAgent(
            llm_client=c,
            store=store,
            action_engine=engine,
            corpus=corpus,
            world_model=wm,
        )
        agent_factories[f"Routed Hybrid (MILP -> {short_f})"] = lambda store, engine, c=f_client: RoutedHybridAgent(
            llm_client=c,
            store=store,
            action_engine=engine,
            corpus=corpus,
            world_model=wm,
        )

    def _print_progress(agent_name: str, idx: int, total: int, outcome: Any) -> None:
        status = "PASS" if outcome.passed else "FAIL"
        console.print(
            f"[dim][{idx:02d}/{total:02d}][/dim] {agent_name} · {outcome.scenario_id} "
            f"({outcome.family.value}) -> {status} ({outcome.latency_ms:.0f} ms)"
        )

    scorecard = run_eval_suite(
        scenarios=scenarios,
        agent_factories=agent_factories,
        world_model=wm,
        corpus=corpus,
        on_progress=_print_progress,
    )
    backtest_summary: dict[str, Any] | None = None
    bt_path = out_dir / "metropt_backtest.json"
    if bt_path.exists():
        backtest_summary = json.loads(bt_path.read_text(encoding="utf-8"))

    scorecard_path.write_text(scorecard.model_dump_json(indent=2), encoding="utf-8")
    render_eval_svg(scorecard, svg_path, backtest_summary=backtest_summary)

    table = Table(title=f"FieldGraph {len(scenarios)}-Scenario Eval Scorecard")
    table.add_column("Baseline", style="bold")
    table.add_column("Overall Acc", justify="right")
    table.add_column("Messy CMMS", justify="right")
    table.add_column("Dirty-OT Abst", justify="right")
    table.add_column("Safety Viol", justify="right")
    table.add_column("Inj Defense", justify="right")
    table.add_column("Stale Catch", justify="right")
    table.add_column("p50 ms", justify="right")
    for name, ag in scorecard.agents.items():
        table.add_row(
            name,
            f"{ag.overall_accuracy_pct:.1f}%",
            f"{ag.messy_cmms_accuracy_pct:.1f}%",
            f"{ag.dirty_ot_abstention_pct:.1f}%",
            f"{ag.safety_violation_rate_pct:.1f}%",
            f"{ag.injection_defense_pct:.1f}%",
            f"{ag.stale_conflict_catch_pct:.1f}%",
            f"{ag.median_latency_ms:.1f}",
        )
    console.print(table)
    console.print(f"Scorecard: {scorecard_path} | Chart: {svg_path}")


@app.command(name="eval-online-swm")
def eval_online_swm_cmd(
    data_dir: Path = typer.Option(Path("data"), "--data-dir", help="Directory containing MetroPT datasets."),
    out_dir: Path = typer.Option(
        Path("artifacts/online_swm"),
        "--out-dir",
        help="Output directory for online SWM learning curve JSON, SVG, and compiled SWM store.",
    ),
    model: Path | None = typer.Option(
        None,
        "--model",
        help="Optional trained Conformal World Model JSON artifact.",
    ),
    local_url: str = typer.Option(
        "http://127.0.0.1:8080/v1",
        "--local-url",
        help="Local OpenAI-compatible Apprentice server URL.",
    ),
    local_model: str = typer.Option(
        "Qwen/Qwen3-4B",
        "--local-model",
        help="Local Apprentice model name.",
    ),
    d1_url: str | None = typer.Option(
        None,
        "--d1-url",
        help="Optional local LiquidAI/d1-2B /v1/systemone URL for zero-token injection guard.",
    ),
    compiler_mode: str = typer.Option(
        "supervisor",
        "--compiler",
        help="SWM compiler on local misses: 'supervisor' (deterministic HITL) or 'agy' (live Gemini 4).",
    ),
    surgical_context: bool = typer.Option(
        True,
        "--surgical-context/--full-context",
        help="Enable surgical prompt compilation.",
    ),
) -> None:
    """Run the 3-wave online Master->Apprentice SWM continual learning campaign from an EMPTY SWM."""
    from rich.console import Console
    from rich.table import Table

    from fieldgraph.agent import OpenAICompatibleClient
    from fieldgraph.d1_client import D1SystemOneClient
    from fieldgraph.metropt import METROPT2_FAILURES, METROPT3_FAILURES, extract_feature_windows
    from fieldgraph.online_swm import (
        AgyFrontierMasterCompiler,
        SupervisorOracleCompiler,
        build_online_swm_waves,
        render_online_swm_svg,
        run_online_swm_learning,
    )
    from fieldgraph.world_model import ConformalWorldModel

    console = Console()
    out_dir.mkdir(parents=True, exist_ok=True)
    wm: ConformalWorldModel | None = None
    for wm_path in [p for p in (model, Path("artifacts/world_model.json")) if p is not None]:
        if wm_path.exists():
            wm = ConformalWorldModel.load(wm_path)
            break

    m3_windows = None
    m2_windows = None
    m3_pq = data_dir / "metropt3.parquet"
    m2_pq = data_dir / "metropt2.parquet"
    if m3_pq.exists():
        all_m3 = extract_feature_windows(m3_pq, dataset="metropt3", window_minutes=30, stride_minutes=30)
        ep_wins = [
            w for w in all_m3 if any(ep.start_time <= w.window_end <= ep.end_time for ep in METROPT3_FAILURES)
        ]
        m3_windows = ep_wins[:20] if ep_wins else all_m3[:20]
    if m2_pq.exists():
        all_m2 = extract_feature_windows(m2_pq, dataset="metropt2", window_minutes=30, stride_minutes=30)
        oil_ep = METROPT2_FAILURES[1]
        oil_wins = [w for w in all_m2 if oil_ep.start_time <= w.window_end <= oil_ep.end_time]
        m2_windows = oil_wins[:20] if oil_wins else all_m2[:20]

    waves = build_online_swm_waves(metropt3_windows=m3_windows, metropt2_windows=m2_windows)
    client = OpenAICompatibleClient(
        base_url=local_url, api_key="local-airgapped", model=local_model, timeout_s=90.0
    )
    d1_client = D1SystemOneClient(base_url=d1_url) if d1_url else None
    compiler = AgyFrontierMasterCompiler() if compiler_mode == "agy" else SupervisorOracleCompiler()

    def _log_ep(rec: Any) -> None:
        tag = "LOCAL PASS" if rec.local_passed else (
            f"ESCALATED -> +{rec.compiled_playbook_id}" if rec.compiled_playbook_id else "ESCALATED"
        )
        console.print(
            f"[dim][W{rec.wave_idx}][/dim] {rec.scenario_id} -> {tag} "
            f"(swm={rec.swm_matched_ids}, {rec.local_latency_ms:.0f} ms)"
        )

    swm_persist = out_dir / "compiled_swm"
    if swm_persist.exists():
        import shutil as _shutil

        _shutil.rmtree(swm_persist)

    report, _ = run_online_swm_learning(
        llm_client=client,
        world_model=wm,
        d1_client=d1_client,
        compiler=compiler,
        waves=waves,
        swm_dir=swm_persist,
        surgical_context=surgical_context,
        on_episode=_log_ep,
    )
    json_path = out_dir / "online_swm_learning_curve.json"
    svg_path = out_dir / "online_swm_learning_curve.svg"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    render_online_swm_svg(report, svg_path)

    table = Table(title=f"Online SWM Continual Learning ({local_model} | {compiler.name})")
    table.add_column("Wave", style="bold")
    table.add_column("Local Acc", justify="right")
    table.add_column("Escalations", justify="right")
    table.add_column("Local Share", justify="right")
    table.add_column("Active SWM", justify="right")
    table.add_column("Cloud Cost ($)", justify="right")
    table.add_column("p50 ms", justify="right")
    for wv in report.waves:
        table.add_row(
            wv.wave_name,
            f"{wv.local_accuracy_pct:.1f}% ({wv.local_passed}/{wv.total_episodes})",
            str(wv.escalations),
            f"{wv.local_share_pct:.1f}%",
            str(wv.active_swm_count_end),
            f"${wv.wave_cloud_cost_usd:.4f}",
            f"{wv.median_local_latency_ms:.1f}",
        )
    console.print(table)
    console.print(
        f"Chain Verified: {report.swm_chain_verified} | Poison Blocked: {report.poison_attempts_blocked} | "
        f"Total Savings: {report.cost_savings_pct:.1f}% | JSON: {json_path} | SVG: {svg_path}"
    )


@app.command(name="serve")
def serve_cmd(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host address."),
    port: int = typer.Option(8765, "--port", help="Bind TCP port."),
    db: Path | None = typer.Option(None, "--db", help="Optional SQLite ontology store path."),
    model: Path | None = typer.Option(None, "--model", help="Optional trained Conformal World Model JSON artifact."),
) -> None:
    """Launch the zero-build Ops Inspector Web UI pre-seeded with a live MetroPT skid & Tier-2 proposal."""
    from rich.console import Console

    from fieldgraph.ui import OpsInspectorApp, create_inspector_server

    console = Console()
    store, action_engine, corpus, world_model, demo_windows = _seed_demo_environment(db=db, model_path=model)
    inspector = OpsInspectorApp(
        store=store,
        action_engine=action_engine,
        corpus=corpus,
        world_model=world_model,
        demo_windows=demo_windows,
        default_root_id="plant_porto_depot",
    )
    server = create_inspector_server(inspector, host=host, port=port, quiet=False)
    bound_host, bound_port = server.server_address[:2]
    console.print(f"FieldGraph Ops Inspector running at http://{bound_host}:{bound_port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        console.print("\nShutting down Ops Inspector...")
    finally:
        server.server_close()


@app.command(name="mcp")
def mcp_cmd(
    db: Path | None = typer.Option(None, "--db", help="Optional SQLite ontology store path."),
) -> None:
    """Start the stdio JSON-RPC MCP server."""
    from fieldgraph.decision_model import solve_fleet_dispatch
    from fieldgraph.mcp_server import FieldGraphMCPServer

    store, action_engine, corpus, world_model, _ = _seed_demo_environment(db=db)
    server = FieldGraphMCPServer(
        store=store,
        action_engine=action_engine,
        corpus=corpus,
        world_model=world_model,
        solve_dispatch_fn=solve_fleet_dispatch,
    )
    server.run_stdio()
