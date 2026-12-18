"""Unit & integration tests for fieldgraph Ops Inspector Web UI and CLI."""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import pytest
from typer.testing import CliRunner

from fieldgraph import __version__
from fieldgraph.cli import app as cli_app
from fieldgraph.types import (
    ActionProposal,
    ActionStatus,
    ActionType,
    AuditEvent,
    BlastRadiusTier,
    EvidenceCitation,
    ObjectType,
    OntologyLink,
    OntologyObject,
    Provenance,
    TelemetryFeatureWindow,
    to_iso,
    utc_now,
)
from fieldgraph.ui import OpsInspectorApp, create_inspector_server, render_inspector_html


# ----------------------------------------------------------------------
# Deterministic in-memory mocks for UI server testing
# ----------------------------------------------------------------------
class MockStore:
    def __init__(self) -> None:
        now = to_iso(utc_now())
        valid = "2020-07-15T14:30:00+00:00"
        self.objects: dict[str, OntologyObject] = {
            "skid_apu_01": OntologyObject(
                object_id="skid_apu_01",
                object_type=ObjectType.SKID,
                object_version=1,
                valid_from=valid,
                tx_from=now,
                properties={"site": "Porto Metro Depot"},
                provenance=Provenance(source_system="scada_opcua", raw_tag="SKID.APU.01", record_id="SK-01"),
            ),
            "apu_primary_01": OntologyObject(
                object_id="apu_primary_01",
                object_type=ObjectType.COMPRESSOR,
                object_version=1,
                valid_from=valid,
                tx_from=now,
                properties={"oil_temp_c": 78.1, "tp3_bar": 7.85, "status": "DEGRADED_WATCH"},
                provenance=Provenance(source_system="plc_metropt3", raw_tag="PLC1.DB40.APU_MAIN", record_id="M3-01"),
            ),
            "part_seal_kit_01": OntologyObject(
                object_id="part_seal_kit_01",
                object_type=ObjectType.SPARE_PART,
                object_version=1,
                valid_from=valid,
                tx_from=now,
                properties={"qty_on_hand": 3},
                provenance=Provenance(source_system="cmms_maximo", raw_tag="INV.SEAL.09", record_id="INV-01"),
            ),
        }
        self.links: list[OntologyLink] = [
            OntologyLink(
                link_id="lnk_1",
                link_type="CONTAINS",
                source_id="skid_apu_01",
                target_id="apu_primary_01",
                valid_from=valid,
                tx_from=now,
            ),
            OntologyLink(
                link_id="lnk_2",
                link_type="REQUIRES_PART",
                source_id="apu_primary_01",
                target_id="part_seal_kit_01",
                valid_from=valid,
                tx_from=now,
            ),
        ]
        self.audit_events: list[AuditEvent] = [
            AuditEvent(
                event_id="ev_1",
                run_id="run_test_001",
                timestamp_tx=now,
                as_of_valid=valid,
                event_type="TOOL_READ",
                actor="triage_agent",
                details={"root_id": "skid_apu_01"},
            ),
            AuditEvent(
                event_id="ev_2",
                run_id="run_test_001",
                timestamp_tx=now,
                as_of_valid=valid,
                event_type="ACTION_PROPOSED",
                actor="triage_agent",
                details={"proposal_id": "prop_conflict_01"},
            ),
        ]
        self.last_subgraph_query: dict[str, Any] = {}

    def list_objects(self) -> list[OntologyObject]:
        return list(self.objects.values())

    def list_links(self) -> list[OntologyLink]:
        return list(self.links)

    def get_object(self, object_id: str) -> OntologyObject | None:
        return self.objects.get(object_id)

    def upsert_object(self, obj: OntologyObject) -> OntologyObject:
        self.objects[obj.object_id] = obj
        return obj

    def get_subgraph(
        self,
        root_id: str,
        as_of_valid: str | None = None,
        as_of_tx: str | None = None,
    ) -> dict[str, Any]:
        self.last_subgraph_query = {
            "root_id": root_id,
            "as_of_valid": as_of_valid,
            "as_of_tx": as_of_tx,
        }
        return {
            "root": self.objects.get(root_id),
            "objects": list(self.objects.values()),
            "links": list(self.links),
        }

    def list_audit_events(self, run_id: str | None = None) -> list[AuditEvent]:
        if run_id is None:
            return list(self.audit_events)
        return [ev for ev in self.audit_events if ev.run_id == run_id]


class MockActionEngine:
    def __init__(self, store: MockStore) -> None:
        self.store = store
        now = to_iso(utc_now())
        valid = "2020-07-15T14:30:00+00:00"
        self.proposals: dict[str, ActionProposal] = {
            "prop_conflict_01": ActionProposal(
                proposal_id="prop_conflict_01",
                run_id="run_test_001",
                action_type=ActionType.CREATE_WORK_ORDER,
                tier=BlastRadiusTier.TIER_2_HITL,
                target_object_id="apu_primary_01",
                payload={"scheduled_slot": "shift_change"},
                rationale="Rising oil temp and TP3 dip justify shift-change derate work order.",
                citations=[
                    EvidenceCitation(source_type="manual_section", ref_id="MAN-APU-04", excerpt="Oil temp > 74C")
                ],
                captured_versions={"apu_primary_01": 1},
                as_of_valid=valid,
                as_of_tx=now,
                status=ActionStatus.STAGED_FOR_APPROVAL,
            ),
            "prop_commit_02": ActionProposal(
                proposal_id="prop_commit_02",
                run_id="run_test_001",
                action_type=ActionType.RESERVE_SPARE_PART,
                tier=BlastRadiusTier.TIER_2_HITL,
                target_object_id="part_seal_kit_01",
                payload={"qty": 1},
                rationale="Reserve one APU seal kit ahead of shift change.",
                citations=[
                    EvidenceCitation(source_type="ontology_object", ref_id="part_seal_kit_01@v1", excerpt="qty=3")
                ],
                captured_versions={"part_seal_kit_01": 1},
                as_of_valid=valid,
                as_of_tx=now,
                status=ActionStatus.STAGED_FOR_APPROVAL,
            ),
            "prop_reject_03": ActionProposal(
                proposal_id="prop_reject_03",
                run_id="run_test_001",
                action_type=ActionType.SCHEDULE_ASSET_SWAP,
                tier=BlastRadiusTier.TIER_2_HITL,
                target_object_id="apu_primary_01",
                payload={"backup_id": "apu_backup_02"},
                rationale="Optional asset swap if supervisor prefers immediate failover.",
                citations=[],
                captured_versions={"apu_primary_01": 1},
                as_of_valid=valid,
                as_of_tx=now,
                status=ActionStatus.STAGED_FOR_APPROVAL,
            ),
        }

    def list_proposals(self) -> list[ActionProposal]:
        return list(self.proposals.values())

    def get_proposal(self, proposal_id: str) -> ActionProposal | None:
        return self.proposals.get(proposal_id)

    def approve_and_commit(self, proposal_id: str, approved_by: str = "supervisor") -> ActionProposal:
        prop = self.proposals[proposal_id]
        for obj_id, cap_ver in prop.captured_versions.items():
            cur = self.store.get_object(obj_id)
            if cur is not None and cur.object_version != cap_ver:
                updated = prop.model_copy(
                    update={
                        "status": ActionStatus.REJECTED_STALE_CONFLICT,
                        "verdict_reason": f"Stale version on {obj_id}: captured v{cap_ver} != current v{cur.object_version}",
                        "approved_by": approved_by,
                    }
                )
                self.proposals[proposal_id] = updated
                return updated

        updated = prop.model_copy(
            update={
                "status": ActionStatus.COMMITTED,
                "verdict_reason": "Committed after OCC check",
                "approved_by": approved_by,
                "committed_at": to_iso(utc_now()),
            }
        )
        self.proposals[proposal_id] = updated
        return updated

    def reject_proposal(self, proposal_id: str, rejected_by: str = "supervisor", reason: str = "Rejected") -> ActionProposal:
        prop = self.proposals[proposal_id]
        updated = prop.model_copy(
            update={
                "status": ActionStatus.REJECTED_BY_SUPERVISOR,
                "verdict_reason": reason,
                "approved_by": rejected_by,
            }
        )
        self.proposals[proposal_id] = updated
        return updated

    def replay_run(self, run_id: str) -> dict[str, Any]:
        return {
            "run_id": run_id,
            "events": [ev.model_dump(mode="json") for ev in self.store.list_audit_events(run_id)],
            "proposals": [p.model_dump(mode="json") for p in self.proposals.values() if p.run_id == run_id],
        }


class MockCorpus:
    def __init__(self) -> None:
        self.documents = [{"doc_id": "MAN-APU-04", "title": "MetroPT APU Troubleshooting"}]


def _http_request(url: str, method: str = "GET", body: dict[str, Any] | None = None) -> tuple[int, str, str]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = Request(url, data=data, headers=headers, method=method)
    with urlopen(req, timeout=5) as resp:
        return resp.status, resp.headers.get("Content-Type", ""), resp.read().decode("utf-8")


@pytest.fixture()
def live_server():
    store = MockStore()
    engine = MockActionEngine(store)
    corpus = MockCorpus()
    demo_window = TelemetryFeatureWindow(
        asset_id="apu_primary_01",
        dataset="metropt3",
        window_start="2020-07-15T13:30:00+00:00",
        window_end="2020-07-15T14:30:00+00:00",
        sample_count=360,
        tp2_mean=8.35,
        tp2_std=0.65,
        tp3_mean=8.02,
        tp3_min=7.40,
        h1_mean=7.90,
        dv_pressure_mean=0.38,
        dv_pressure_max=1.30,
        reservoirs_mean=8.00,
        oil_temp_mean=78.1,
        oil_temp_max=82.0,
        oil_temp_slope_per_hr=1.70,
        motor_current_mean=6.20,
        motor_current_max=7.45,
        motor_current_std=0.52,
        comp_duty_ratio=0.79,
        dv_electric_duty_ratio=0.28,
        lps_active_ratio=0.08,
        oil_level_low_ratio=0.10,
        pressure_switch_ratio=0.90,
    )
    inspector = OpsInspectorApp(
        store=store,
        action_engine=engine,
        corpus=corpus,
        world_model=None,
        demo_windows={"apu_primary_01": demo_window},
        default_root_id="skid_apu_01",
    )
    server = create_inspector_server(inspector, host="127.0.0.1", port=0, quiet=True)
    host, port = server.server_address[:2]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://{host}:{port}", store, engine
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


# ----------------------------------------------------------------------
# HTML & Offline Air-Gapped Tests
# ----------------------------------------------------------------------
def test_render_inspector_html_valid_and_zero_external_cdn() -> None:
    html = render_inspector_html()
    assert html.startswith("<!DOCTYPE html>")
    assert "<html" in html and "</html>" in html
    assert "Asset Subgraph" in html
    assert "Conformal World Model" in html
    assert "Supervisor Approval Queue" in html
    assert "Bi-Temporal Replay Inspector" in html
    assert "Simulate Concurrent Tech Edit" in html

    # Strictly zero external CDN scripts, stylesheets, or @import URLs
    assert not re.search(r'<script[^>]+src=["\']https?://', html, re.IGNORECASE)
    assert not re.search(r'<link[^>]+href=["\']https?://', html, re.IGNORECASE)
    assert not re.search(r"@import\s+url\(['\"]?https?://", html, re.IGNORECASE)


# ----------------------------------------------------------------------
# Live HTTP Endpoints & OCC Stale Conflict Walkthrough Tests
# ----------------------------------------------------------------------
def test_inspector_http_endpoints_and_live_stale_conflict(live_server) -> None:
    base_url, store, _engine = live_server

    # 1. GET / serves offline HTML
    status, ctype, html = _http_request(f"{base_url}/")
    assert status == 200
    assert "text/html" in ctype
    assert "FieldGraph Ops Inspector" in html

    # 2. GET /api/overview
    status, ctype, raw = _http_request(f"{base_url}/api/overview")
    assert status == 200
    assert "application/json" in ctype
    overview = json.loads(raw)
    assert overview["counts"]["objects"] == 3
    assert overview["counts"]["links"] == 2
    assert overview["counts"]["proposals_pending"] == 3
    assert overview["counts"]["audit_events"] == 2
    assert overview["default_root_id"] == "skid_apu_01"

    # 3. GET /api/subgraph/<root_id>?as_of_valid=...&as_of_tx=...
    valid_q = "2020-07-15T14:30:00+00:00"
    tx_q = "2020-07-15T14:35:00+00:00"
    status, _, raw = _http_request(
        f"{base_url}/api/subgraph/skid_apu_01?as_of_valid={valid_q}&as_of_tx={tx_q}"
    )
    assert status == 200
    sub = json.loads(raw)
    assert sub["root_id"] == "skid_apu_01"
    assert len(sub["objects"]) == 3
    assert len(sub["links"]) == 2
    assert store.last_subgraph_query["as_of_valid"] == valid_q
    assert store.last_subgraph_query["as_of_tx"] == tx_q

    # 4. GET /api/forecast/<asset_id> -> Conformal World Model + HiGHS MILP
    status, _, raw = _http_request(f"{base_url}/api/forecast/apu_primary_01")
    assert status == 200
    fc_resp = json.loads(raw)
    assert fc_resp["asset_id"] == "apu_primary_01"
    assert len(fc_resp["forecast"]["counterfactuals"]) == 4
    plan = fc_resp["dispatch_plan"]
    assert plan["solver_status"] in ("OPTIMAL_HIGHS", "OPTIMAL", "FALLBACK_MIN")
    assert len(plan["allocations"]) == 1
    assert plan["solve_ms"] < 50.0  # generous CI bound; typically < 2 ms
    labels = {row["label"] for row in fc_resp["slot_comparison"]}
    assert {"Stop Now", "Shift Change", "Next Planned Window", "Defer"} == labels
    assert sum(1 for row in fc_resp["slot_comparison"] if row["selected"]) == 1

    # 5. GET /api/proposals
    status, _, raw = _http_request(f"{base_url}/api/proposals")
    assert status == 200
    props = json.loads(raw)
    assert props["count"] == 3

    # 6. Happy-path approve -> COMMITTED
    status, _, raw = _http_request(
        f"{base_url}/api/proposals/prop_commit_02/approve",
        method="POST",
        body={"approved_by": "supervisor_demo"},
    )
    assert status == 200
    committed = json.loads(raw)
    assert committed["status"] == ActionStatus.COMMITTED.value
    assert committed["approved_by"] == "supervisor_demo"

    # 7. Live OCC Stale Conflict: simulate-conflict -> approve -> REJECTED_STALE_CONFLICT
    assert store.get_object("apu_primary_01").object_version == 1
    status, _, raw = _http_request(
        f"{base_url}/api/proposals/prop_conflict_01/simulate-conflict",
        method="POST",
        body={"technician": "tech_shift_b"},
    )
    assert status == 200
    sim = json.loads(raw)
    assert sim["ok"] is True
    assert sim["previous_version"] == 1
    assert sim["new_version"] == 2
    assert sim["conflict_armed"] is True
    assert store.get_object("apu_primary_01").object_version == 2

    status, _, raw = _http_request(
        f"{base_url}/api/proposals/prop_conflict_01/approve",
        method="POST",
        body={"approved_by": "supervisor_demo"},
    )
    assert status == 200
    rejected = json.loads(raw)
    assert rejected["status"] == ActionStatus.REJECTED_STALE_CONFLICT.value
    assert any(d["object_id"] == "apu_primary_01" and d["stale"] is True for d in rejected["version_diff"])
    diff_item = next(d for d in rejected["version_diff"] if d["object_id"] == "apu_primary_01")
    assert diff_item["captured_version"] == 1
    assert diff_item["current_version"] == 2

    # 8. Reject button endpoint
    status, _, raw = _http_request(
        f"{base_url}/api/proposals/prop_reject_03/reject",
        method="POST",
        body={"rejected_by": "supervisor_demo", "reason": "Defer asset swap"},
    )
    assert status == 200
    rej_sup = json.loads(raw)
    assert rej_sup["status"] == ActionStatus.REJECTED_BY_SUPERVISOR.value

    # 9. GET /api/replay/<run_id>
    status, _, raw = _http_request(f"{base_url}/api/replay/run_test_001")
    assert status == 200
    replay = json.loads(raw)
    assert replay["run_id"] == "run_test_001"
    assert len(replay["events"]) == 2
    assert len(replay["proposals"]) == 3


# ----------------------------------------------------------------------
# CLI Tests via Typer CliRunner
# ----------------------------------------------------------------------
def test_cli_version_and_help() -> None:
    runner = CliRunner()

    res_ver = runner.invoke(cli_app, ["version"])
    assert res_ver.exit_code == 0
    assert f"fieldgraph {__version__}" in res_ver.output

    res_help = runner.invoke(cli_app, ["--help"])
    assert res_help.exit_code == 0
    for cmd_name in (
        "version",
        "ingest",
        "train-world",
        "optimize",
        "triage",
        "replay",
        "eval",
        "serve",
        "mcp",
    ):
        assert cmd_name in res_help.output

    res_opt_help = runner.invoke(cli_app, ["optimize", "--help"], env={"NO_COLOR": "1", "TERM": "dumb"})
    assert res_opt_help.exit_code == 0
    assert "--lambda" in re.sub(r"\x1b\[[0-9;]*m", "", res_opt_help.output)


def test_cli_optimize_triage_and_replay() -> None:
    runner = CliRunner()

    res_opt = runner.invoke(cli_app, ["optimize", "--lambda", "0.5"])
    assert res_opt.exit_code == 0
    assert "apu_primary_01" in res_opt.output
    assert "Solve Latency" in res_opt.output

    res_triage = runner.invoke(
        cli_app,
        ["triage", "--asset", "apu_primary_01", "--note", "Check [TAG-01] oil temp", "--backend", "rules"],
    )
    assert res_triage.exit_code == 0
    # Verify Rich Panel with Text preserved literal brackets!
    assert "[TAG-01]" in res_triage.output
    assert "[manual_section:APU-4.1]" in res_triage.output

    res_replay = runner.invoke(cli_app, ["replay", "run_demo_apu_001"])
    assert res_replay.exit_code == 0
    assert "Bi-Temporal Replay [run_demo_apu_001]" in res_replay.output
    assert "TOOL_READ" in res_replay.output


def test_cli_ingest_csv_to_zstd_parquet(tmp_path: Path) -> None:
    csv_path = tmp_path / "MetroPT3(AirCompressor).csv"
    csv_path.write_text(
        "timestamp,TP2,TP3,Oil_temperature,Motor_current\n"
        "2020-07-15 14:00:00,8.4,8.1,76.2,5.8\n"
        "2020-07-15 14:00:10,8.3,8.0,76.5,5.9\n",
        encoding="utf-8",
    )
    runner = CliRunner()
    res = runner.invoke(cli_app, ["ingest", "--data-dir", str(tmp_path)])
    assert res.exit_code == 0
    assert (tmp_path / "metropt3.parquet").exists()
    assert "metropt3" in res.output


def test_inspector_handles_stale_version_exception_and_bfs_fallback() -> None:
    from fieldgraph.types import StaleVersionError

    class MinimalStore:
        def __init__(self) -> None:
            now = to_iso(utc_now())
            self.objects = {
                "skid_1": OntologyObject(
                    object_id="skid_1",
                    object_type=ObjectType.SKID,
                    object_version=1,
                    valid_from=now,
                    tx_from=now,
                ),
                "apu_1": OntologyObject(
                    object_id="apu_1",
                    object_type=ObjectType.COMPRESSOR,
                    object_version=2,
                    valid_from=now,
                    tx_from=now,
                ),
            }
            self.links = [
                OntologyLink(
                    link_id="l1",
                    link_type="CONTAINS",
                    source_id="skid_1",
                    target_id="apu_1",
                    valid_from=now,
                    tx_from=now,
                )
            ]

    class RaisingEngine:
        def __init__(self) -> None:
            now = to_iso(utc_now())
            self.proposals = {
                "p1": ActionProposal(
                    proposal_id="p1",
                    run_id="r1",
                    action_type=ActionType.CREATE_WORK_ORDER,
                    tier=BlastRadiusTier.TIER_2_HITL,
                    target_object_id="apu_1",
                    rationale="Test OCC exception path",
                    captured_versions={"apu_1": 1},
                    as_of_valid=now,
                    as_of_tx=now,
                    status=ActionStatus.STAGED_FOR_APPROVAL,
                )
            }

        def approve_and_commit(self, proposal_id: str, approved_by: str = "sup") -> ActionProposal:
            raise StaleVersionError("apu_1 expected v1, got v2")

    app = OpsInspectorApp(store=MinimalStore(), action_engine=RaisingEngine(), corpus=MockCorpus())
    sub = app.get_subgraph("skid_1")
    assert {o["object_id"] for o in sub["objects"]} == {"skid_1", "apu_1"}
    assert len(sub["links"]) == 1

    res = app.approve_proposal("p1", approved_by="supervisor")
    assert res["status"] == ActionStatus.REJECTED_STALE_CONFLICT.value
    assert res["version_diff"][0]["stale"] is True
    assert res["version_diff"][0]["captured_version"] == 1
    assert res["version_diff"][0]["current_version"] == 2


# ----------------------------------------------------------------------
# Zero Hardcoded Personal Paths Guard
# ----------------------------------------------------------------------
def test_zero_hardcoded_personal_paths() -> None:
    src_root = Path(__file__).resolve().parent.parent / "src" / "fieldgraph"
    forbidden_patterns = [
        r"/Users/",
        r"/home/",
        r"/tmp/fieldgraph-wt",
        r"C:\\Users\\",
    ]
    for filename in ("ui.py", "cli.py"):
        content = (src_root / filename).read_text(encoding="utf-8")
        for pat in forbidden_patterns:
            assert not re.search(pat, content), f"Found forbidden hardcoded path pattern {pat!r} in {filename}"
