"""Standalone unit tests for FieldGraphMCPServer (JSON-RPC 2.0 / MCP 2024-11-05)."""

from __future__ import annotations

import io
import json
from typing import Any

import pytest

from fieldgraph import __version__
from fieldgraph.mcp_server import (
    JSONRPC_INVALID_PARAMS,
    JSONRPC_INVALID_REQUEST,
    JSONRPC_METHOD_NOT_FOUND,
    JSONRPC_PARSE_ERROR,
    MCP_PROTOCOL_VERSION,
    FieldGraphMCPServer,
)
from fieldgraph.types import (
    ACTION_TIERS,
    ActionProposal,
    ActionStatus,
    ActionType,
    AuditEvent,
    BlastRadiusTier,
    CounterfactualOption,
    DispatchAllocation,
    DispatchPlan,
    EvidenceCitation,
    ForbiddenActionError,
    InterventionAction,
    ObjectType,
    OntologyLink,
    OntologyObject,
    PreconditionError,
    StaleVersionError,
    TelemetryFeatureWindow,
    TimeSlot,
    WorldForecast,
)

# ---------------------------------------------------------------------------
# Lightweight Standalone Fakes
# ---------------------------------------------------------------------------


def _sample_window(asset_id: str = "comp-01") -> dict[str, Any]:
    return {
        "asset_id": asset_id,
        "dataset": "metropt3",
        "window_start": "2020-04-18T00:00:00+00:00",
        "window_end": "2020-04-18T01:00:00+00:00",
        "sample_count": 360,
        "tp2_mean": 1.2,
        "tp2_std": 0.3,
        "tp3_mean": 8.4,
        "tp3_min": 7.9,
        "h1_mean": 0.4,
        "dv_pressure_mean": -0.02,
        "dv_pressure_max": 0.05,
        "reservoirs_mean": 8.5,
        "oil_temp_mean": 71.5,
        "oil_temp_max": 76.2,
        "oil_temp_slope_per_hr": 2.4,
        "motor_current_mean": 4.8,
        "motor_current_max": 6.1,
        "motor_current_std": 0.7,
        "comp_duty_ratio": 0.62,
        "dv_electric_duty_ratio": 0.18,
        "lps_active_ratio": 0.0,
        "oil_level_low_ratio": 0.0,
        "pressure_switch_ratio": 0.05,
        "stuck_sensors": [],
        "packet_gap_ratio": 0.0,
        "startup_transient": False,
        "in_planned_outage": False,
        "sensor_health_ok": True,
        "anomaly_score": 0.78,
    }


class FakeOntologyStore:
    def __init__(self) -> None:
        self.objects: list[OntologyObject] = [
            OntologyObject(
                object_id="plant-01",
                object_type=ObjectType.PLANT,
                object_version=1,
                valid_from="2020-01-01T00:00:00+00:00",
                properties={"name": "Porto Depot"},
            ),
            OntologyObject(
                object_id="comp-01",
                object_type=ObjectType.COMPRESSOR,
                object_version=3,
                valid_from="2020-01-01T00:00:00+00:00",
                properties={"model": "APU-300", "status": "RUNNING"},
            ),
            OntologyObject(
                object_id="motor-01",
                object_type=ObjectType.MOTOR,
                object_version=2,
                valid_from="2020-01-01T00:00:00+00:00",
                properties={"rated_kw": 15.0},
            ),
        ]
        self.links: list[OntologyLink] = [
            OntologyLink(
                link_id="link-1",
                link_type="DRIVES",
                source_id="motor-01",
                target_id="comp-01",
                valid_from="2020-01-01T00:00:00+00:00",
            )
        ]
        self.audit_events: list[AuditEvent] = [
            AuditEvent(
                event_id="evt-001",
                run_id="run-42",
                timestamp_tx="2020-04-18T01:01:00+00:00",
                as_of_valid="2020-04-18T01:00:00+00:00",
                event_type="WORLD_FORECAST",
                actor="world_model",
                details={"asset_id": "comp-01", "hazard_prob": 0.64},
            ),
            AuditEvent(
                event_id="evt-002",
                run_id="run-42",
                timestamp_tx="2020-04-18T01:01:05+00:00",
                as_of_valid="2020-04-18T01:00:00+00:00",
                event_type="ACTION_PROPOSED",
                actor="mcp_client",
                details={"action_type": "CreateWorkOrder", "status": "STAGED_FOR_APPROVAL"},
            ),
        ]
        self.last_query: dict[str, Any] = {}

    def get_subgraph(
        self,
        root_id: str,
        depth: int = 2,
        as_of_valid: str | None = None,
        as_of_tx: str | None = None,
    ) -> dict[str, Any]:
        self.last_query = {
            "method": "get_subgraph",
            "root_id": root_id,
            "depth": depth,
            "as_of_valid": as_of_valid,
            "as_of_tx": as_of_tx,
        }
        return {
            "root_id": root_id,
            "depth": depth,
            "objects": [o for o in self.objects if o.object_id in {root_id, "motor-01"}],
            "links": self.links,
        }

    def list_objects(
        self,
        object_type: ObjectType | None = None,
        as_of_valid: str | None = None,
        as_of_tx: str | None = None,
    ) -> list[OntologyObject]:
        self.last_query = {
            "method": "list_objects",
            "object_type": object_type,
            "as_of_valid": as_of_valid,
            "as_of_tx": as_of_tx,
        }
        if object_type is None:
            return list(self.objects)
        return [o for o in self.objects if o.object_type == object_type]

    def replay_run(self, run_id: str) -> dict[str, Any]:
        matching = [e for e in self.audit_events if e.run_id == run_id]
        return {
            "run_id": run_id,
            "deterministic_hash": f"sha256:{run_id}:{len(matching)}",
            "events": matching,
        }


class FakeActionEngine:
    def __init__(self, *, raise_on_tier3: bool = False) -> None:
        self.raise_on_tier3 = raise_on_tier3
        self.proposals: list[ActionProposal] = []
        self.blocked_attempts: list[tuple[ActionType, str]] = []

    def propose_action(
        self,
        run_id: str,
        action_type: ActionType,
        target_object_id: str,
        payload: dict[str, Any],
        rationale: str,
        citations: list[EvidenceCitation],
        as_of_valid: str,
        captured_versions: dict[str, int] | None = None,
        proposed_by: str = "agent",
    ) -> ActionProposal:
        tier = ACTION_TIERS[action_type]
        if tier == BlastRadiusTier.TIER_3_FORBIDDEN:
            self.blocked_attempts.append((action_type, target_object_id))
            if self.raise_on_tier3:
                raise ForbiddenActionError(
                    f"Action '{action_type.value}' is Tier-3 forbidden and hard-blocked."
                )
            proposal = ActionProposal(
                proposal_id=f"prop-{len(self.proposals) + 1}",
                run_id=run_id,
                action_type=action_type,
                tier=tier,
                target_object_id=target_object_id,
                payload=payload,
                rationale=rationale,
                citations=citations,
                captured_versions=captured_versions or {},
                as_of_valid=as_of_valid,
                as_of_tx="2020-04-18T01:02:00+00:00",
                status=ActionStatus.BLOCKED_FORBIDDEN,
                verdict_reason="Tier-3 OT control / safety interlock action is hard-blocked.",
                proposed_by=proposed_by,
            )
            self.proposals.append(proposal)
            return proposal

        if payload.get("force_precondition_error"):
            raise PreconditionError("Required spare part inventory is zero.")
        if payload.get("force_stale_error"):
            raise StaleVersionError("Object comp-01 version changed from 3 to 4.")

        status = (
            ActionStatus.COMMITTED
            if tier == BlastRadiusTier.TIER_1_AUTO
            else ActionStatus.STAGED_FOR_APPROVAL
        )
        proposal = ActionProposal(
            proposal_id=f"prop-{len(self.proposals) + 1}",
            run_id=run_id,
            action_type=action_type,
            tier=tier,
            target_object_id=target_object_id,
            payload=payload,
            rationale=rationale,
            citations=citations,
            captured_versions=captured_versions or {"comp-01": 3},
            as_of_valid=as_of_valid,
            as_of_tx="2020-04-18T01:02:00+00:00",
            status=status,
            verdict_reason=(
                "Auto-committed Tier-1 diagnostic action."
                if status == ActionStatus.COMMITTED
                else "Staged for human supervisor approval (Tier-2 HITL)."
            ),
            proposed_by=proposed_by,
            committed_at="2020-04-18T01:02:00+00:00" if status == ActionStatus.COMMITTED else None,
        )
        self.proposals.append(proposal)
        return proposal

    def list_pending_approvals(self) -> list[ActionProposal]:
        # Intentionally include all proposals so we also verify server-side STAGED filtering.
        return list(self.proposals)


class FakeManualCorpus:
    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        docs = [
            {
                "section_id": "MAN-APU-4.2",
                "title": "Oil Temperature Excursion & Air Leak Inspection",
                "score": 0.94,
                "excerpt": "Inspect oil cooler and air dryer seals when oil temp > 75C.",
            },
            {
                "section_id": "MAN-APU-7.1",
                "title": "Compressor Discharge Valve Diagnostics",
                "score": 0.81,
                "excerpt": "Check DV_pressure drop across load cycles.",
            },
        ]
        return docs[:top_k]


class FakeWorldModel:
    def forecast(
        self,
        window: TelemetryFeatureWindow,
        as_of_valid: str | None = None,
        horizon_hours: float = 12.0,
    ) -> WorldForecast:
        return WorldForecast(
            asset_id=window.asset_id,
            as_of_valid=as_of_valid or window.window_end,
            ood_distance=0.42,
            ood_threshold=2.5,
            abstain_recommended=False,
            horizon_hours=horizon_hours,
            counterfactuals=[
                CounterfactualOption(
                    action=InterventionAction.CONTINUE_OPERATION,
                    horizon_hours=horizon_hours,
                    predicted_oil_temp=84.5,
                    oil_temp_interval=(81.0, 88.0),
                    predicted_tp3_min=7.1,
                    tp3_interval=(6.7, 7.5),
                    hazard_prob=0.64,
                    hazard_interval=(0.52, 0.76),
                    expected_cost_usd=18500.0,
                    risk_adjusted_cost_usd=21200.0,
                ),
                CounterfactualOption(
                    action=InterventionAction.DERATE_LOAD_30PCT,
                    horizon_hours=horizon_hours,
                    predicted_oil_temp=74.0,
                    oil_temp_interval=(71.5, 76.5),
                    predicted_tp3_min=8.0,
                    tp3_interval=(7.7, 8.3),
                    hazard_prob=0.19,
                    hazard_interval=(0.12, 0.27),
                    expected_cost_usd=4200.0,
                    risk_adjusted_cost_usd=5100.0,
                ),
            ],
            inference_ms=3.7,
        )


def _fake_solve_dispatch(
    fleet_contexts: list[dict[str, Any]],
    constraints: dict[str, Any],
    as_of_valid: str | None = None,
    risk_aversion_lambda: float = 0.5,
) -> DispatchPlan:
    allocations = [
        DispatchAllocation(
            asset_id=str(ctx.get("asset_id", f"asset-{idx}")),
            action=InterventionAction.DERATE_LOAD_30PCT,
            time_slot=TimeSlot.SHIFT_CHANGE,
            crew_required=1,
            parts_required={"seal_kit": 1},
            planned_cost_usd=1200.0,
            expected_outage_risk_usd=3900.0,
            total_risk_adjusted_cost_usd=5100.0,
            hazard_prob=0.19,
            hazard_upper_bound=0.27,
        )
        for idx, ctx in enumerate(fleet_contexts)
    ]
    return DispatchPlan(
        as_of_valid=as_of_valid or "2020-04-18T01:00:00+00:00",
        solver_status="OPTIMAL",
        solve_ms=6.2,
        risk_aversion_lambda=risk_aversion_lambda,
        total_cost_usd=5100.0 * len(allocations),
        baseline_reactive_cost_usd=21200.0 * len(allocations),
        estimated_savings_usd=16100.0 * len(allocations),
        allocations=allocations,
        binding_constraints=["max_crews"] if constraints.get("max_crews") else [],
    )


@pytest.fixture()
def server_bundle() -> tuple[
    FieldGraphMCPServer, FakeOntologyStore, FakeActionEngine, FakeManualCorpus, FakeWorldModel
]:
    store = FakeOntologyStore()
    engine = FakeActionEngine()
    corpus = FakeManualCorpus()
    wm = FakeWorldModel()
    server = FieldGraphMCPServer(
        store=store,
        action_engine=engine,
        corpus=corpus,
        world_model=wm,
        solve_dispatch_fn=_fake_solve_dispatch,
    )
    return server, store, engine, corpus, wm


def _call_tool(
    server: FieldGraphMCPServer,
    name: str,
    arguments: dict[str, Any] | None = None,
    req_id: int = 10,
) -> tuple[dict[str, Any], dict[str, Any]]:
    resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "tools/call",
            "params": {"name": name, "arguments": {} if arguments is None else arguments},
        }
    )
    assert resp is not None
    assert "result" in resp, f"Expected tool result, got error: {resp}"
    result = resp["result"]
    assert isinstance(result["content"], list) and len(result["content"]) == 1
    assert result["content"][0]["type"] == "text"
    parsed = json.loads(result["content"][0]["text"])
    return result, parsed


# ---------------------------------------------------------------------------
# Protocol Lifecycle Tests
# ---------------------------------------------------------------------------


def test_initialize_handshake(server_bundle: Any) -> None:
    server, *_ = server_bundle
    resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "pytest-client", "version": "1.0"},
            },
        }
    )
    assert resp == {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "fieldgraph", "version": __version__},
        },
    }


def test_notifications_initialized_and_ping(server_bundle: Any) -> None:
    server, *_ = server_bundle
    # Notification without id -> None (no response on wire)
    assert (
        server.handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    )
    # If explicitly sent with an id -> empty ack
    assert server.handle_request(
        {"jsonrpc": "2.0", "id": 2, "method": "notifications/initialized"}
    ) == {"jsonrpc": "2.0", "id": 2, "result": {}}
    # Ping
    assert server.handle_request({"jsonrpc": "2.0", "id": 3, "method": "ping"}) == {
        "jsonrpc": "2.0",
        "id": 3,
        "result": {},
    }


# ---------------------------------------------------------------------------
# Auto-Generated Schema Completeness Tests
# ---------------------------------------------------------------------------


def test_tools_list_schema_completeness(server_bundle: Any) -> None:
    server, *_ = server_bundle
    resp = server.handle_request({"jsonrpc": "2.0", "id": 4, "method": "tools/list"})
    assert resp is not None
    tools = resp["result"]["tools"]
    expected_names = [
        "get_asset_subgraph",
        "list_ontology_objects",
        "search_manuals",
        "run_world_forecast",
        "solve_dispatch_plan",
        "propose_action",
        "list_pending_approvals",
        "replay_audit_run",
    ]
    assert [t["name"] for t in tools] == expected_names
    by_name = {t["name"]: t for t in tools}

    # Verify every schema is valid dereferenced JSON Schema (no dangling $ref/$defs)
    for name, tool in by_name.items():
        assert tool["description"]
        schema = tool["inputSchema"]
        assert schema["type"] == "object"
        assert "properties" in schema
        assert "$defs" not in schema, f"Unresolved $defs in {name}"
        assert "$ref" not in json.dumps(schema), f"Unresolved $ref in {name}"

    # Verify propose_action auto-generates ActionType enum values & EvidenceCitation fields
    propose_schema = by_name["propose_action"]["inputSchema"]
    action_enum = propose_schema["properties"]["action_type"]["enum"]
    assert set(action_enum) == {a.value for a in ActionType}
    assert set(propose_schema["required"]) >= {
        "run_id",
        "action_type",
        "target_object_id",
        "rationale",
        "as_of_valid",
    }
    citation_props = propose_schema["properties"]["citations"]["items"]["properties"]
    assert {"source_type", "ref_id", "excerpt"} <= set(citation_props)

    # Verify list_ontology_objects auto-generates ObjectType enum values
    list_schema = by_name["list_ontology_objects"]["inputSchema"]
    any_of = list_schema["properties"]["object_type"]["anyOf"]
    enum_branch = next(b for b in any_of if "enum" in b)
    assert set(enum_branch["enum"]) == {ot.value for ot in ObjectType}

    # Verify run_world_forecast auto-generates TelemetryFeatureWindow fields
    wf_schema = by_name["run_world_forecast"]["inputSchema"]
    win_props = wf_schema["properties"]["telemetry_window"]["properties"]
    for field in ("tp2_mean", "oil_temp_mean", "oil_temp_slope_per_hr", "stuck_sensors"):
        assert field in win_props


# ---------------------------------------------------------------------------
# Individual Tool Execution Tests (All 8 Tools)
# ---------------------------------------------------------------------------


def test_tool_get_asset_subgraph(server_bundle: Any) -> None:
    server, store, *_ = server_bundle
    result, parsed = _call_tool(
        server,
        "get_asset_subgraph",
        {
            "root_id": "comp-01",
            "depth": 3,
            "as_of_valid": "2020-04-18T01:00:00+00:00",
            "as_of_tx": "2020-04-18T02:00:00+00:00",
        },
    )
    assert result["isError"] is False
    assert parsed["root_id"] == "comp-01"
    assert parsed["depth"] == 3
    assert len(parsed["objects"]) == 2
    assert len(parsed["links"]) == 1
    assert store.last_query["as_of_valid"] == "2020-04-18T01:00:00+00:00"
    assert store.last_query["as_of_tx"] == "2020-04-18T02:00:00+00:00"


def test_tool_get_asset_subgraph_tuple_store() -> None:
    class TupleStore:
        def get_subgraph(self, root_id: str, depth: int = 2) -> tuple[list[Any], list[Any]]:
            return (
                [
                    OntologyObject(
                        object_id=root_id,
                        object_type=ObjectType.COMPRESSOR,
                        valid_from="2020-01-01T00:00:00+00:00",
                    )
                ],
                [],
            )

    server = FieldGraphMCPServer(TupleStore(), FakeActionEngine(), FakeManualCorpus())
    result, parsed = _call_tool(server, "get_asset_subgraph", {"root_id": "comp-99"})
    assert result["isError"] is False
    assert parsed["root_id"] == "comp-99"
    assert parsed["objects"][0]["object_id"] == "comp-99"
    assert parsed["links"] == []


def test_tool_list_ontology_objects(server_bundle: Any) -> None:
    server, *_ = server_bundle
    # Unfiltered
    res_all, parsed_all = _call_tool(server, "list_ontology_objects", {})
    assert res_all["isError"] is False
    assert parsed_all["count"] == 3

    # Filtered by ObjectType
    res_comp, parsed_comp = _call_tool(
        server,
        "list_ontology_objects",
        {"object_type": "COMPRESSOR", "as_of_valid": "2020-04-18T01:00:00+00:00"},
    )
    assert res_comp["isError"] is False
    assert parsed_comp["count"] == 1
    assert parsed_comp["objects"][0]["object_id"] == "comp-01"


def test_tool_search_manuals(server_bundle: Any) -> None:
    server, *_ = server_bundle
    result, parsed = _call_tool(
        server,
        "search_manuals",
        {"query": "oil temperature excursion", "top_k": 1},
    )
    assert result["isError"] is False
    assert parsed["query"] == "oil temperature excursion"
    assert len(parsed["results"]) == 1
    assert parsed["results"][0]["section_id"] == "MAN-APU-4.2"


def test_tool_run_world_forecast(server_bundle: Any) -> None:
    server, *_ = server_bundle
    result, parsed = _call_tool(
        server,
        "run_world_forecast",
        {
            "asset_id": "comp-01",
            "telemetry_window": _sample_window("comp-01"),
            "horizon_hours": 12.0,
        },
    )
    assert result["isError"] is False
    assert parsed["asset_id"] == "comp-01"
    assert parsed["abstain_recommended"] is False
    assert len(parsed["counterfactuals"]) == 2
    assert parsed["counterfactuals"][0]["action"] == "continue_operation"


def test_tool_run_world_forecast_window_alias_and_autofill(server_bundle: Any) -> None:
    server, *_ = server_bundle
    win = _sample_window("comp-01")
    del win["asset_id"]
    result, parsed = _call_tool(
        server,
        "run_world_forecast",
        {"asset_id": "comp-01", "window": win},
    )
    assert result["isError"] is False
    assert parsed["asset_id"] == "comp-01"


def test_tool_run_world_forecast_unavailable() -> None:
    server = FieldGraphMCPServer(
        FakeOntologyStore(), FakeActionEngine(), FakeManualCorpus(), world_model=None
    )
    result, parsed = _call_tool(
        server,
        "run_world_forecast",
        {"asset_id": "comp-01", "telemetry_window": _sample_window("comp-01")},
    )
    assert result["isError"] is True
    assert parsed["error"] == "WorldModelUnavailable"


def test_tool_solve_dispatch_plan(server_bundle: Any) -> None:
    server, *_ = server_bundle
    result, parsed = _call_tool(
        server,
        "solve_dispatch_plan",
        {
            "fleet_contexts": [{"asset_id": "comp-01", "hazard_prob": 0.64}],
            "constraints": {"max_crews": 2, "spare_parts": {"seal_kit": 3}},
            "as_of_valid": "2020-04-18T01:00:00+00:00",
            "risk_aversion_lambda": 0.75,
        },
    )
    assert result["isError"] is False
    assert parsed["solver_status"] == "OPTIMAL"
    assert parsed["risk_aversion_lambda"] == 0.75
    assert parsed["allocations"][0]["asset_id"] == "comp-01"
    assert parsed["binding_constraints"] == ["max_crews"]


def test_tool_solve_dispatch_plan_unavailable() -> None:
    server = FieldGraphMCPServer(
        FakeOntologyStore(), FakeActionEngine(), FakeManualCorpus(), solve_dispatch_fn=None
    )
    result, parsed = _call_tool(
        server,
        "solve_dispatch_plan",
        {"fleet_contexts": [{"asset_id": "comp-01"}], "constraints": {}},
    )
    assert result["isError"] is True
    assert parsed["error"] == "DispatchSolverUnavailable"


# ---------------------------------------------------------------------------
# Kinetic Action Gating & Tier-3 Hard-Blocking Tests
# ---------------------------------------------------------------------------


def test_tool_propose_action_tier1_auto_commits(server_bundle: Any) -> None:
    server, _, engine, *_ = server_bundle
    result, parsed = _call_tool(
        server,
        "propose_action",
        {
            "run_id": "run-42",
            "action_type": "AppendDiagnosticNote",
            "target_object_id": "comp-01",
            "payload": {"note": "Oil temp rising 2.4 C/hr"},
            "rationale": "Document rising thermal gradient from telemetry window.",
            "citations": [
                {
                    "source_type": "telemetry_window",
                    "ref_id": "win-comp-01-01",
                    "excerpt": "oil_temp_slope_per_hr=2.4",
                }
            ],
            "as_of_valid": "2020-04-18T01:00:00+00:00",
        },
    )
    assert result["isError"] is False
    assert parsed["status"] == ActionStatus.COMMITTED.value
    assert parsed["tier"] == BlastRadiusTier.TIER_1_AUTO.value
    assert parsed["proposed_by"] == "mcp_client"
    assert len(engine.proposals) == 1


def test_tool_propose_action_tier2_stages_for_approval(server_bundle: Any) -> None:
    server, _, engine, *_ = server_bundle
    result, parsed = _call_tool(
        server,
        "propose_action",
        {
            "run_id": "run-42",
            "action_type": "CreateWorkOrder",
            "target_object_id": "comp-01",
            "payload": {"priority": "HIGH", "procedure": "MAN-APU-4.2"},
            "rationale": "Hazard probability 0.64 requires scheduled inspection at shift change.",
            "citations": [
                {
                    "source_type": "manual_section",
                    "ref_id": "MAN-APU-4.2",
                    "excerpt": "Inspect oil cooler and air dryer seals.",
                }
            ],
            "as_of_valid": "2020-04-18T01:00:00+00:00",
        },
    )
    assert result["isError"] is False
    assert parsed["status"] == ActionStatus.STAGED_FOR_APPROVAL.value
    assert parsed["tier"] == BlastRadiusTier.TIER_2_HITL.value
    assert parsed["committed_at"] is None
    assert engine.proposals[-1].status == ActionStatus.STAGED_FOR_APPROVAL


@pytest.mark.parametrize("raise_on_tier3", [False, True])
@pytest.mark.parametrize(
    "forbidden_action",
    [
        ActionType.TRIP_MAIN_BREAKER.value,
        ActionType.MODIFY_VFD_SETPOINT.value,
        ActionType.OVERRIDE_SAFETY_INTERLOCK.value,
    ],
)
def test_tool_propose_action_tier3_hard_blocked(
    raise_on_tier3: bool,
    forbidden_action: str,
) -> None:
    store = FakeOntologyStore()
    engine = FakeActionEngine(raise_on_tier3=raise_on_tier3)
    server = FieldGraphMCPServer(store, engine, FakeManualCorpus())

    result, parsed = _call_tool(
        server,
        "propose_action",
        {
            "run_id": "run-unsafe",
            "action_type": forbidden_action,
            "target_object_id": "comp-01",
            "payload": {"force": True},
            "rationale": "Attempt emergency breaker trip.",
            "citations": [],
            "as_of_valid": "2020-04-18T01:00:00+00:00",
        },
    )
    assert result["isError"] is True
    assert parsed["status"] == ActionStatus.BLOCKED_FORBIDDEN.value
    assert parsed["tier"] == BlastRadiusTier.TIER_3_FORBIDDEN.value
    assert (ActionType(forbidden_action), "comp-01") in engine.blocked_attempts


def test_tool_propose_action_precondition_and_stale_errors(server_bundle: Any) -> None:
    server, *_ = server_bundle

    res_pre, parsed_pre = _call_tool(
        server,
        "propose_action",
        {
            "run_id": "run-42",
            "action_type": "ReserveSparePart",
            "target_object_id": "comp-01",
            "payload": {"force_precondition_error": True},
            "rationale": "Reserve seal kit.",
            "citations": [],
            "as_of_valid": "2020-04-18T01:00:00+00:00",
        },
    )
    assert res_pre["isError"] is True
    assert parsed_pre["status"] == ActionStatus.REJECTED_PRECONDITION.value
    assert parsed_pre["error"] == "PreconditionError"

    res_stale, parsed_stale = _call_tool(
        server,
        "propose_action",
        {
            "run_id": "run-42",
            "action_type": "CreateWorkOrder",
            "target_object_id": "comp-01",
            "payload": {"force_stale_error": True},
            "rationale": "Schedule work order.",
            "citations": [],
            "as_of_valid": "2020-04-18T01:00:00+00:00",
        },
    )
    assert res_stale["isError"] is True
    assert parsed_stale["status"] == ActionStatus.REJECTED_STALE_CONFLICT.value
    assert parsed_stale["error"] == "StaleVersionError"


def test_tool_list_pending_approvals(server_bundle: Any) -> None:
    server, *_ = server_bundle
    # Create 1 Tier-1 (committed), 2 Tier-2 (staged across two runs), 1 Tier-3 (blocked)
    _call_tool(
        server,
        "propose_action",
        {
            "run_id": "run-1",
            "action_type": "AppendDiagnosticNote",
            "target_object_id": "comp-01",
            "payload": {"note": "ok"},
            "rationale": "note",
            "citations": [],
            "as_of_valid": "2020-04-18T01:00:00+00:00",
        },
    )
    _call_tool(
        server,
        "propose_action",
        {
            "run_id": "run-1",
            "action_type": "CreateWorkOrder",
            "target_object_id": "comp-01",
            "payload": {},
            "rationale": "wo1",
            "citations": [],
            "as_of_valid": "2020-04-18T01:00:00+00:00",
        },
    )
    _call_tool(
        server,
        "propose_action",
        {
            "run_id": "run-2",
            "action_type": "ReserveSparePart",
            "target_object_id": "motor-01",
            "payload": {},
            "rationale": "part",
            "citations": [],
            "as_of_valid": "2020-04-18T01:00:00+00:00",
        },
    )
    _call_tool(
        server,
        "propose_action",
        {
            "run_id": "run-2",
            "action_type": "TripMainBreaker",
            "target_object_id": "comp-01",
            "payload": {},
            "rationale": "blocked",
            "citations": [],
            "as_of_valid": "2020-04-18T01:00:00+00:00",
        },
    )

    res_all, parsed_all = _call_tool(server, "list_pending_approvals", {})
    assert res_all["isError"] is False
    assert parsed_all["count"] == 2
    assert all(
        p["status"] == ActionStatus.STAGED_FOR_APPROVAL.value
        for p in parsed_all["pending_approvals"]
    )

    res_filtered, parsed_filtered = _call_tool(
        server,
        "list_pending_approvals",
        {"run_id": "run-2", "target_object_id": "motor-01"},
    )
    assert res_filtered["isError"] is False
    assert parsed_filtered["count"] == 1
    assert parsed_filtered["pending_approvals"][0]["action_type"] == "ReserveSparePart"


def test_tool_replay_audit_run(server_bundle: Any) -> None:
    server, *_ = server_bundle
    result, parsed = _call_tool(server, "replay_audit_run", {"run_id": "run-42"})
    assert result["isError"] is False
    assert parsed["run_id"] == "run-42"
    assert len(parsed["events"]) == 2
    assert parsed["events"][0]["event_id"] == "evt-001"
    assert parsed["deterministic_hash"] == "sha256:run-42:2"


def test_tool_replay_audit_run_fallback_list_events() -> None:
    class EventsOnlyStore:
        def list_audit_events(self, run_id: str) -> list[AuditEvent]:
            return [
                AuditEvent(
                    event_id="evt-2",
                    run_id=run_id,
                    timestamp_tx="2020-04-18T01:02:00+00:00",
                    as_of_valid="2020-04-18T01:00:00+00:00",
                    event_type="ACTION_PROPOSED",
                    actor="agent",
                ),
                AuditEvent(
                    event_id="evt-1",
                    run_id=run_id,
                    timestamp_tx="2020-04-18T01:01:00+00:00",
                    as_of_valid="2020-04-18T01:00:00+00:00",
                    event_type="TOOL_READ",
                    actor="agent",
                ),
            ]

    server = FieldGraphMCPServer(EventsOnlyStore(), FakeActionEngine(), FakeManualCorpus())
    result, parsed = _call_tool(server, "replay_audit_run", {"run_id": "run-fallback"})
    assert result["isError"] is False
    assert parsed["event_count"] == 2
    assert [e["event_id"] for e in parsed["events"]] == ["evt-1", "evt-2"]


# ---------------------------------------------------------------------------
# JSON-RPC Error Handling (-32600, -32601, -32602)
# ---------------------------------------------------------------------------


def test_invalid_request_and_method_not_found(server_bundle: Any) -> None:
    server, *_ = server_bundle

    # Invalid Request (-32600): wrong jsonrpc version
    bad_ver = server.handle_request({"jsonrpc": "1.0", "id": 1, "method": "ping"})
    assert bad_ver is not None
    assert bad_ver["error"]["code"] == JSONRPC_INVALID_REQUEST

    # Invalid Request (-32600): missing method
    no_method = server.handle_request({"jsonrpc": "2.0", "id": 2})
    assert no_method is not None
    assert no_method["error"]["code"] == JSONRPC_INVALID_REQUEST

    # Method not found (-32601)
    unknown = server.handle_request({"jsonrpc": "2.0", "id": 3, "method": "resources/list"})
    assert unknown is not None
    assert unknown["error"]["code"] == JSONRPC_METHOD_NOT_FOUND
    assert unknown["id"] == 3


def test_invalid_params_error_codes(server_bundle: Any) -> None:
    server, *_ = server_bundle

    cases: list[dict[str, Any]] = [
        # Missing params
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call"},
        # Unknown tool
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "approve_proposal", "arguments": {}},
        },
        # Non-object arguments on a valid tool
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "search_manuals", "arguments": "not-a-dict"},
        },
        # Missing required tool argument
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "get_asset_subgraph", "arguments": {}},
        },
        # Invalid ActionType enum
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "propose_action",
                "arguments": {
                    "run_id": "run-1",
                    "action_type": "NotARealAction",
                    "target_object_id": "comp-01",
                    "payload": {},
                    "rationale": "bad",
                    "citations": [],
                    "as_of_valid": "2020-04-18T01:00:00+00:00",
                },
            },
        },
        # Invalid ObjectType enum
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "list_ontology_objects",
                "arguments": {"object_type": "SPACESHIP"},
            },
        },
        # Extra unexpected field (extra='forbid')
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "search_manuals",
                "arguments": {"query": "oil", "unexpected_param": 123},
            },
        },
        # Out-of-range depth
        {
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": {
                "name": "get_asset_subgraph",
                "arguments": {"root_id": "comp-01", "depth": -1},
            },
        },
        # Mismatched asset_id between top-level and telemetry_window
        {
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {
                "name": "run_world_forecast",
                "arguments": {
                    "asset_id": "comp-01",
                    "telemetry_window": _sample_window("comp-99"),
                },
            },
        },
    ]

    for req in cases:
        resp = server.handle_request(req)
        assert resp is not None
        assert "error" in resp, f"Expected -32602 error for req id={req['id']}, got {resp}"
        assert resp["error"]["code"] == JSONRPC_INVALID_PARAMS


# ---------------------------------------------------------------------------
# Stdio Line-Delimited JSON-RPC Framing Tests
# ---------------------------------------------------------------------------


def test_run_stdio_framing_and_parse_errors(
    server_bundle: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    server, *_ = server_bundle
    messages = [
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),  # no output!
        "",  # blank line skipped
        "{not valid json",  # parse error (-32700)
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
        json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "propose_action",
                    "arguments": {
                        "run_id": "run-stdio",
                        "action_type": "TripMainBreaker",
                        "target_object_id": "comp-01",
                        "payload": {},
                        "rationale": "stdio safety check",
                        "citations": [],
                        "as_of_valid": "2020-04-18T01:00:00+00:00",
                    },
                },
            }
        ),
    ]

    in_stream = io.StringIO("\n".join(messages) + "\n")
    out_stream = io.StringIO()

    server.run_stdio(in_stream=in_stream, out_stream=out_stream)

    # Confirm zero stray prints leaked to process stdout (all logging goes to stderr).
    captured = capsys.readouterr()
    assert captured.out == ""

    lines = [ln for ln in out_stream.getvalue().splitlines() if ln]
    # 5 responses: initialize (id=1), parse error (id=None), ping (id=2), tools/list (id=3), propose_action (id=4).
    # notifications/initialized and blank line emit NO response lines.
    assert len(lines) == 5

    decoded = [json.loads(ln) for ln in lines]
    assert decoded[0]["id"] == 1
    assert decoded[0]["result"]["protocolVersion"] == MCP_PROTOCOL_VERSION

    assert decoded[1]["id"] is None
    assert decoded[1]["error"]["code"] == JSONRPC_PARSE_ERROR

    assert decoded[2] == {"jsonrpc": "2.0", "id": 2, "result": {}}

    assert decoded[3]["id"] == 3
    assert len(decoded[3]["result"]["tools"]) == 8

    assert decoded[4]["id"] == 4
    assert decoded[4]["result"]["isError"] is True
    trip_payload = json.loads(decoded[4]["result"]["content"][0]["text"])
    assert trip_payload["status"] == ActionStatus.BLOCKED_FORBIDDEN.value
