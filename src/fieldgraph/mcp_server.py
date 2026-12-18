"""Thin, auto-generated, safety-gated MCP JSON-RPC 2.0 server for fieldgraph.

Exposes 8 typed tools whose JSON Schemas are auto-generated directly from
canonical Pydantic models and enums in :mod:`fieldgraph.types`:

- Tier 0 (Read-Only):
  1. ``get_asset_subgraph``
  2. ``list_ontology_objects``
  3. ``search_manuals``
  4. ``run_world_forecast``
  5. ``solve_dispatch_plan``
  7. ``list_pending_approvals``
  8. ``replay_audit_run``
- Kinetic-Gated:
  6. ``propose_action`` — routes exclusively through ``action_engine.propose_action``
     so Tier-3 OT control actions are hard-blocked and Tier-2 actions are staged
     for human supervisor approval (never directly committed by an MCP client).
"""

from __future__ import annotations

import copy
import dataclasses
import inspect
import json
import logging
import sys
from collections.abc import Callable
from datetime import datetime
from enum import Enum
from typing import Any, TextIO

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from fieldgraph import __version__
from fieldgraph.types import (
    ACTION_TIERS,
    ActionProposal,
    ActionStatus,
    ActionType,
    BlastRadiusTier,
    EvidenceCitation,
    FieldGraphError,
    ForbiddenActionError,
    ObjectType,
    PreconditionError,
    StaleVersionError,
    TelemetryFeatureWindow,
    to_iso,
)

__all__ = [
    "FieldGraphMCPServer",
    "MCP_PROTOCOL_VERSION",
    "JSONRPC_PARSE_ERROR",
    "JSONRPC_INVALID_REQUEST",
    "JSONRPC_METHOD_NOT_FOUND",
    "JSONRPC_INVALID_PARAMS",
    "JSONRPC_INTERNAL_ERROR",
]

MCP_PROTOCOL_VERSION = "2024-11-05"

JSONRPC_PARSE_ERROR = -32700
JSONRPC_INVALID_REQUEST = -32600
JSONRPC_METHOD_NOT_FOUND = -32601
JSONRPC_INVALID_PARAMS = -32602
JSONRPC_INTERNAL_ERROR = -32603

_logger = logging.getLogger(__name__)
if not _logger.handlers:
    _stderr_handler = logging.StreamHandler(sys.stderr)
    _stderr_handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    _logger.addHandler(_stderr_handler)
_logger.propagate = False


# ---------------------------------------------------------------------------
# Typed Pydantic v2 Tool Argument Models (source of truth for JSON Schemas)
# ---------------------------------------------------------------------------


class GetAssetSubgraphArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    root_id: str = Field(..., min_length=1, description="Root ontology object_id to expand.")
    depth: int = Field(
        default=2,
        ge=0,
        le=10,
        description="Maximum hop depth for neighborhood traversal.",
    )
    as_of_valid: str | None = Field(
        default=None,
        description="Optional ISO-8601 valid-time timestamp for bi-temporal query.",
    )
    as_of_tx: str | None = Field(
        default=None,
        description="Optional ISO-8601 transaction-time timestamp for bi-temporal query.",
    )


class ListOntologyObjectsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    object_type: ObjectType | None = Field(
        default=None,
        description="Optional ontology ObjectType filter.",
    )
    as_of_valid: str | None = Field(
        default=None,
        description="Optional ISO-8601 valid-time timestamp for bi-temporal query.",
    )
    as_of_tx: str | None = Field(
        default=None,
        description="Optional ISO-8601 transaction-time timestamp for bi-temporal query.",
    )


class SearchManualsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        ...,
        min_length=1,
        description="Search query over maintenance manuals, SOPs, and CMMS notes.",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Maximum number of top matching manual sections to return.",
    )


class RunWorldForecastArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset_id: str = Field(..., min_length=1, description="Target asset_id to forecast.")
    telemetry_window: TelemetryFeatureWindow = Field(
        ...,
        description="Deterministic TelemetryFeatureWindow feature summary for the asset.",
    )
    as_of_valid: str | None = Field(
        default=None,
        description="Optional ISO-8601 valid-time timestamp for the forecast.",
    )
    horizon_hours: float | None = Field(
        default=None,
        gt=0.0,
        description="Optional forecast horizon in hours.",
    )

    @model_validator(mode="before")
    @classmethod
    def _normalize_window_input(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        normalized = dict(data)
        # Accept common aliases while preserving strict schema validation.
        if "telemetry_window" not in normalized:
            for alias in ("window", "feature_window"):
                if alias in normalized:
                    normalized["telemetry_window"] = normalized.pop(alias)
                    break
        win = normalized.get("telemetry_window")
        asset_id = normalized.get("asset_id")
        if isinstance(win, dict) and isinstance(asset_id, str) and asset_id:
            if "asset_id" not in win:
                win = dict(win)
                win["asset_id"] = asset_id
                normalized["telemetry_window"] = win
            elif win["asset_id"] != asset_id:
                raise ValueError(
                    f"asset_id mismatch: top-level '{asset_id}' != telemetry_window.asset_id '{win['asset_id']}'"
                )
        return normalized


class SolveDispatchPlanArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fleet_contexts: list[dict[str, Any]] = Field(
        ...,
        min_length=1,
        description="Per-asset dispatch contexts (asset_id, forecasts/counterfactuals, costs, crew/parts requirements).",
    )
    constraints: dict[str, Any] = Field(
        default_factory=dict,
        description="Fleet-level operational constraints (crews, spare parts inventory, outage limits, risk aversion).",
    )
    as_of_valid: str | None = Field(
        default=None,
        description="Optional ISO-8601 valid-time timestamp for the dispatch plan.",
    )
    risk_aversion_lambda: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional risk-aversion weight applied to conformal hazard upper bounds.",
    )


class ProposeActionArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(
        ...,
        min_length=1,
        description="Audit run identifier linking this proposal to a triage run.",
    )
    action_type: ActionType = Field(
        ...,
        description="Typed kinetic ActionType from the fieldgraph ontology.",
    )
    target_object_id: str = Field(
        ...,
        min_length=1,
        description="Target ontology object_id for the proposed action.",
    )
    payload: dict[str, Any] = Field(
        default_factory=dict,
        description="Action-specific typed parameter payload.",
    )
    rationale: str = Field(
        ...,
        min_length=1,
        description="Evidence-grounded rationale justifying the proposed action.",
    )
    citations: list[EvidenceCitation] = Field(
        default_factory=list,
        description="List of EvidenceCitation records grounding the proposal.",
    )
    as_of_valid: str = Field(
        ...,
        min_length=1,
        description="ISO-8601 valid-time timestamp at which the evidence was evaluated.",
    )
    captured_versions: dict[str, int] | None = Field(
        default=None,
        description="Optional optimistic-concurrency version map captured before proposing.",
    )


class ListPendingApprovalsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str | None = Field(
        default=None,
        description="Optional run_id filter for STAGED_FOR_APPROVAL proposals.",
    )
    target_object_id: str | None = Field(
        default=None,
        description="Optional target_object_id filter for STAGED_FOR_APPROVAL proposals.",
    )


class ReplayAuditRunArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(
        ...,
        min_length=1,
        description="Audit run identifier for deterministic bi-temporal replay.",
    )


# ---------------------------------------------------------------------------
# Schema & Serialization Helpers
# ---------------------------------------------------------------------------


def _inline_json_schema_refs(schema: dict[str, Any]) -> dict[str, Any]:
    """Dereference local Pydantic ``#/$defs/...`` references inline for clean MCP schemas."""
    defs = schema.get("$defs") or {}

    def _resolve(node: Any, seen: frozenset[str] = frozenset()) -> Any:
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.startswith("#/$defs/"):
                def_name = ref[len("#/$defs/") :]
                if def_name in defs and def_name not in seen:
                    resolved = copy.deepcopy(defs[def_name])
                    for k, v in node.items():
                        if k != "$ref":
                            resolved[k] = v
                    return _resolve(resolved, seen | {def_name})
            return {k: _resolve(v, seen) for k, v in node.items() if k != "$defs"}
        if isinstance(node, list):
            return [_resolve(item, seen) for item in node]
        return node

    result = _resolve(copy.deepcopy(schema))
    result.pop("$defs", None)
    return result


def _build_input_schema(model_cls: type[BaseModel]) -> dict[str, Any]:
    """Auto-generate a clean, dereferenced JSON Schema directly from a Pydantic model."""
    raw = model_cls.model_json_schema()
    schema = _inline_json_schema_refs(raw)
    schema.setdefault("type", "object")
    schema.setdefault("properties", {})
    return schema


def _to_jsonable(value: Any) -> Any:
    """Recursively convert Pydantic models, enums, dataclasses, and datetimes to JSON primitives."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, datetime):
        return to_iso(value)
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _to_jsonable(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_jsonable(v) for v in value]
    return str(value)


def _call_with_supported_kwargs(fn: Callable[..., Any], kwargs: dict[str, Any]) -> Any:
    """Invoke ``fn`` passing only keyword arguments present in its signature (unless ``**kwargs``)."""
    sig = inspect.signature(fn)
    params = sig.parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if accepts_var_kw:
        return fn(**kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in params}
    return fn(**filtered)


def _resolve_method(obj: Any, names: tuple[str, ...]) -> Callable[..., Any] | None:
    if obj is None:
        return None
    for name in names:
        attr = getattr(obj, name, None)
        if callable(attr):
            return attr
    if callable(obj):
        return obj
    return None


def _tier_summary_text() -> str:
    """Auto-generate human-readable blast-radius tier documentation from ``ACTION_TIERS``."""
    by_tier: dict[BlastRadiusTier, list[str]] = {
        BlastRadiusTier.TIER_1_AUTO: [],
        BlastRadiusTier.TIER_2_HITL: [],
        BlastRadiusTier.TIER_3_FORBIDDEN: [],
    }
    for action in ActionType:
        tier = ACTION_TIERS[action]
        by_tier.setdefault(tier, []).append(action.value)
    return (
        f"Tier-1 auto-commit: {', '.join(by_tier[BlastRadiusTier.TIER_1_AUTO])}; "
        f"Tier-2 staged HITL approval (never auto-committed): {', '.join(by_tier[BlastRadiusTier.TIER_2_HITL])}; "
        f"Tier-3 hard-blocked: {', '.join(by_tier[BlastRadiusTier.TIER_3_FORBIDDEN])}."
    )


def _jsonrpc_result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(
    req_id: Any,
    code: int,
    message: str,
    data: Any = None,
) -> dict[str, Any]:
    error_obj: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        error_obj["data"] = _to_jsonable(data)
    return {"jsonrpc": "2.0", "id": req_id, "error": error_obj}


def _mcp_tool_result(payload: Any, *, is_error: bool = False) -> dict[str, Any]:
    text = json.dumps(_to_jsonable(payload), sort_keys=True)
    return {
        "content": [{"type": "text", "text": text}],
        "isError": is_error,
    }


# ---------------------------------------------------------------------------
# FieldGraphMCPServer
# ---------------------------------------------------------------------------


class _ToolSpec:
    __slots__ = ("name", "description", "arg_model", "handler")

    def __init__(
        self,
        name: str,
        description: str,
        arg_model: type[BaseModel],
        handler: Callable[[Any], tuple[Any, bool]],
    ) -> None:
        self.name = name
        self.description = description
        self.arg_model = arg_model
        self.handler = handler

    def to_mcp_definition(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": _build_input_schema(self.arg_model),
        }


class FieldGraphMCPServer:
    """Thin, auto-generated, safety-gated MCP JSON-RPC 2.0 server for fieldgraph.

    All kinetic mutations route exclusively through ``action_engine.propose_action``;
    Tier-3 actions are hard-blocked and Tier-2 actions are staged for human supervisor
    approval (no approval/commit tool is exposed to MCP clients).
    """

    def __init__(
        self,
        store: Any,
        action_engine: Any,
        corpus: Any,
        world_model: Any | None = None,
        solve_dispatch_fn: Callable[..., Any] | None = None,
        *,
        server_name: str = "fieldgraph",
        server_version: str = __version__,
    ) -> None:
        self.store = store
        self.action_engine = action_engine
        self.corpus = corpus
        self.world_model = world_model
        self.solve_dispatch_fn = solve_dispatch_fn
        self.server_name = server_name
        self.server_version = server_version
        self._initialized = False

        self._tools: dict[str, _ToolSpec] = {
            spec.name: spec
            for spec in (
                _ToolSpec(
                    name="get_asset_subgraph",
                    description=(
                        "[Tier 0 Read-Only] Retrieve a bi-temporal ontology neighborhood "
                        "subgraph rooted at root_id up to the requested hop depth."
                    ),
                    arg_model=GetAssetSubgraphArgs,
                    handler=self._tool_get_asset_subgraph,
                ),
                _ToolSpec(
                    name="list_ontology_objects",
                    description=(
                        "[Tier 0 Read-Only] List bi-temporal ontology objects, optionally "
                        "filtered by ObjectType and valid/transaction timestamps."
                    ),
                    arg_model=ListOntologyObjectsArgs,
                    handler=self._tool_list_ontology_objects,
                ),
                _ToolSpec(
                    name="search_manuals",
                    description=(
                        "[Tier 0 Read-Only] Search industrial maintenance manuals, SOPs, "
                        "and CMMS notes for grounded operational guidance."
                    ),
                    arg_model=SearchManualsArgs,
                    handler=self._tool_search_manuals,
                ),
                _ToolSpec(
                    name="run_world_forecast",
                    description=(
                        "[Tier 0 Read-Only] Run the conformal world model on an asset's "
                        "TelemetryFeatureWindow to estimate counterfactual trajectories and hazard."
                    ),
                    arg_model=RunWorldForecastArgs,
                    handler=self._tool_run_world_forecast,
                ),
                _ToolSpec(
                    name="solve_dispatch_plan",
                    description=(
                        "[Tier 0 Read-Only] Solve a fleet-wide risk-adjusted maintenance "
                        "dispatch plan under crew, spare-part, and operational constraints."
                    ),
                    arg_model=SolveDispatchPlanArgs,
                    handler=self._tool_solve_dispatch_plan,
                ),
                _ToolSpec(
                    name="propose_action",
                    description=(
                        "[Kinetic-Gated] Propose a typed ontology action routed through the "
                        "deterministic ActionEngine. " + _tier_summary_text()
                    ),
                    arg_model=ProposeActionArgs,
                    handler=self._tool_propose_action,
                ),
                _ToolSpec(
                    name="list_pending_approvals",
                    description=(
                        "[Tier 0 Read-Only] List all Tier-2 action proposals currently "
                        "STAGED_FOR_APPROVAL awaiting human supervisor review."
                    ),
                    arg_model=ListPendingApprovalsArgs,
                    handler=self._tool_list_pending_approvals,
                ),
                _ToolSpec(
                    name="replay_audit_run",
                    description=(
                        "[Tier 0 Read-Only] Return the deterministic bi-temporal audit "
                        "replay trace for a given run_id."
                    ),
                    arg_model=ReplayAuditRunArgs,
                    handler=self._tool_replay_audit_run,
                ),
            )
        }

    # ------------------------------------------------------------------
    # Public JSON-RPC 2.0 / MCP Interface
    # ------------------------------------------------------------------

    def get_tool_definitions(self) -> list[dict[str, Any]]:
        """Return auto-generated MCP tool definitions with JSON Schemas."""
        return [spec.to_mcp_definition() for spec in self._tools.values()]

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any] | None:
        """Handle a single MCP JSON-RPC 2.0 request synchronously.

        Returns a JSON-RPC 2.0 response dict, or ``None`` for notifications
        (requests without an ``id``).
        """
        if not isinstance(req, dict):
            return _jsonrpc_error(None, JSONRPC_INVALID_REQUEST, "Request must be a JSON object")

        has_id = "id" in req and req["id"] is not None
        req_id = req.get("id")

        if req.get("jsonrpc") != "2.0":
            return _jsonrpc_error(
                req_id if has_id else None,
                JSONRPC_INVALID_REQUEST,
                "Invalid Request: 'jsonrpc' must be '2.0'",
            )

        method = req.get("method")
        if not isinstance(method, str) or not method:
            return _jsonrpc_error(
                req_id if has_id else None,
                JSONRPC_INVALID_REQUEST,
                "Invalid Request: 'method' must be a non-empty string",
            )

        params = req.get("params")
        if params is not None and not isinstance(params, dict):
            if not has_id:
                return None
            return _jsonrpc_error(
                req_id,
                JSONRPC_INVALID_PARAMS,
                "Invalid params: 'params' must be an object",
            )

        try:
            if method == "initialize":
                self._initialized = True
                result = {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {
                        "name": self.server_name,
                        "version": self.server_version,
                    },
                }
                return _jsonrpc_result(req_id, result) if has_id else None

            if method == "notifications/initialized":
                self._initialized = True
                return _jsonrpc_result(req_id, {}) if has_id else None

            if method == "ping":
                return _jsonrpc_result(req_id, {}) if has_id else None

            if method == "tools/list":
                return _jsonrpc_result(req_id, {"tools": self.get_tool_definitions()}) if has_id else None

            if method == "tools/call":
                return self._handle_tools_call(req_id, params, has_id=has_id)

            if not has_id and method.startswith("notifications/"):
                return None

            if not has_id:
                return None

            return _jsonrpc_error(
                req_id,
                JSONRPC_METHOD_NOT_FOUND,
                f"Method not found: {method}",
            )
        except Exception as exc:  # pragma: no cover - defensive top-level guard
            _logger.exception("Unhandled server error processing method %s", method)
            if not has_id:
                return None
            return _jsonrpc_error(req_id, JSONRPC_INTERNAL_ERROR, f"Internal error: {exc}")

    def run_stdio(
        self,
        in_stream: TextIO | None = None,
        out_stream: TextIO | None = None,
    ) -> None:
        """Run line-delimited JSON-RPC 2.0 over stdin/stdout (logging exclusively to stderr)."""
        reader = in_stream if in_stream is not None else sys.stdin
        writer = out_stream if out_stream is not None else sys.stdout
        _logger.info(
            "Starting %s MCP stdio server v%s (protocol %s)",
            self.server_name,
            self.server_version,
            MCP_PROTOCOL_VERSION,
        )

        for raw_line in reader:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError as exc:
                _logger.warning("JSON parse error on stdio input: %s", exc)
                err = _jsonrpc_error(None, JSONRPC_PARSE_ERROR, "Parse error", str(exc))
                writer.write(json.dumps(err, separators=(",", ":")) + "\n")
                writer.flush()
                continue

            resp = self.handle_request(req)
            if resp is not None:
                writer.write(json.dumps(resp, separators=(",", ":")) + "\n")
                writer.flush()

    # ------------------------------------------------------------------
    # Tool Dispatch & Validation
    # ------------------------------------------------------------------

    def _handle_tools_call(
        self,
        req_id: Any,
        params: dict[str, Any] | None,
        *,
        has_id: bool,
    ) -> dict[str, Any] | None:
        if params is None:
            if not has_id:
                return None
            return _jsonrpc_error(
                req_id,
                JSONRPC_INVALID_PARAMS,
                "Invalid params: tools/call requires 'name' and optional 'arguments'",
            )

        tool_name = params.get("name")
        if not isinstance(tool_name, str) or not tool_name:
            if not has_id:
                return None
            return _jsonrpc_error(
                req_id,
                JSONRPC_INVALID_PARAMS,
                "Invalid params: 'name' must be a non-empty string",
            )

        spec = self._tools.get(tool_name)
        if spec is None:
            if not has_id:
                return None
            return _jsonrpc_error(
                req_id,
                JSONRPC_INVALID_PARAMS,
                f"Unknown tool: {tool_name}",
            )

        raw_args = params.get("arguments", {})
        if raw_args is None:
            raw_args = {}
        if not isinstance(raw_args, dict):
            if not has_id:
                return None
            return _jsonrpc_error(
                req_id,
                JSONRPC_INVALID_PARAMS,
                "Invalid params: 'arguments' must be an object",
            )

        try:
            validated_args = spec.arg_model.model_validate(raw_args)
        except ValidationError as exc:
            if not has_id:
                return None
            return _jsonrpc_error(
                req_id,
                JSONRPC_INVALID_PARAMS,
                f"Invalid arguments for tool '{tool_name}'",
                data=exc.errors(include_url=False),
            )

        try:
            payload, is_error = spec.handler(validated_args)
        except ForbiddenActionError as exc:
            _logger.warning("Blocked forbidden action in tool %s: %s", tool_name, exc)
            payload = {
                "error": "ForbiddenActionError",
                "status": ActionStatus.BLOCKED_FORBIDDEN.value,
                "message": str(exc),
            }
            is_error = True
        except (PreconditionError, StaleVersionError, FieldGraphError) as exc:
            _logger.warning("Domain error in tool %s: %s", tool_name, exc)
            payload = {"error": type(exc).__name__, "message": str(exc)}
            is_error = True
        except Exception as exc:
            _logger.exception("Execution error in tool %s", tool_name)
            payload = {"error": type(exc).__name__, "message": str(exc)}
            is_error = True

        if not has_id:
            return None
        return _jsonrpc_result(req_id, _mcp_tool_result(payload, is_error=is_error))

    # ------------------------------------------------------------------
    # Tool Handlers
    # ------------------------------------------------------------------

    def _tool_get_asset_subgraph(self, args: GetAssetSubgraphArgs) -> tuple[Any, bool]:
        fn = _resolve_method(self.store, ("get_subgraph", "get_asset_subgraph"))
        if fn is None:
            return {"error": "StoreMethodUnavailable", "message": "store lacks get_subgraph"}, True

        result = _call_with_supported_kwargs(
            fn,
            {
                "root_id": args.root_id,
                "depth": args.depth,
                "as_of_valid": args.as_of_valid,
                "as_of_tx": args.as_of_tx,
            },
        )
        if isinstance(result, tuple) and len(result) == 2:
            objects, links = result
            return {
                "root_id": args.root_id,
                "depth": args.depth,
                "objects": _to_jsonable(objects),
                "links": _to_jsonable(links),
            }, False
        return _to_jsonable(result), False

    def _tool_list_ontology_objects(self, args: ListOntologyObjectsArgs) -> tuple[Any, bool]:
        fn = _resolve_method(self.store, ("list_objects", "list_ontology_objects", "get_objects"))
        if fn is None:
            return {"error": "StoreMethodUnavailable", "message": "store lacks list_objects"}, True

        result = _call_with_supported_kwargs(
            fn,
            {
                "object_type": args.object_type,
                "as_of_valid": args.as_of_valid,
                "as_of_tx": args.as_of_tx,
            },
        )
        if isinstance(result, list):
            items = _to_jsonable(result)
            return {"count": len(items), "objects": items}, False
        return _to_jsonable(result), False

    def _tool_search_manuals(self, args: SearchManualsArgs) -> tuple[Any, bool]:
        fn = _resolve_method(self.corpus, ("search", "search_manuals", "query"))
        if fn is None:
            return {"error": "CorpusUnavailable", "message": "No searchable corpus configured"}, True

        sig = inspect.signature(fn)
        params = sig.parameters
        kwargs: dict[str, Any] = {"query": args.query}
        if "top_k" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            kwargs["top_k"] = args.top_k
        elif "k" in params:
            kwargs["k"] = args.top_k
        elif "limit" in params:
            kwargs["limit"] = args.top_k

        result = _call_with_supported_kwargs(fn, kwargs)
        if isinstance(result, list):
            items = _to_jsonable(result)
            return {"query": args.query, "top_k": args.top_k, "results": items}, False
        return _to_jsonable(result), False

    def _tool_run_world_forecast(self, args: RunWorldForecastArgs) -> tuple[Any, bool]:
        if self.world_model is None:
            return {
                "error": "WorldModelUnavailable",
                "message": "No world_model configured on MCP server",
            }, True

        fn = _resolve_method(
            self.world_model,
            ("forecast", "predict", "run_forecast", "predict_counterfactuals"),
        )
        if fn is None:
            return {
                "error": "WorldModelUnavailable",
                "message": "Configured world_model has no forecast/predict callable",
            }, True

        sig = inspect.signature(fn)
        params = sig.parameters
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        kwargs: dict[str, Any] = {}

        if "asset_id" in params or accepts_var_kw:
            kwargs["asset_id"] = args.asset_id

        window_param_matched = False
        for candidate in ("window", "telemetry_window", "feature_window", "features"):
            if candidate in params:
                kwargs[candidate] = args.telemetry_window
                window_param_matched = True
                break
        if not window_param_matched and accepts_var_kw:
            kwargs["window"] = args.telemetry_window
            window_param_matched = True

        if args.as_of_valid is not None and ("as_of_valid" in params or accepts_var_kw):
            kwargs["as_of_valid"] = args.as_of_valid
        if args.horizon_hours is not None and ("horizon_hours" in params or accepts_var_kw):
            kwargs["horizon_hours"] = args.horizon_hours

        if not window_param_matched:
            result = fn(args.telemetry_window)
        else:
            result = _call_with_supported_kwargs(fn, kwargs)
        return _to_jsonable(result), False

    def _tool_solve_dispatch_plan(self, args: SolveDispatchPlanArgs) -> tuple[Any, bool]:
        if self.solve_dispatch_fn is None:
            return {
                "error": "DispatchSolverUnavailable",
                "message": "No solve_dispatch_fn configured on MCP server",
            }, True

        fn = self.solve_dispatch_fn
        sig = inspect.signature(fn)
        params = sig.parameters
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        kwargs: dict[str, Any] = {}

        ctx_matched = False
        for candidate in ("fleet_contexts", "contexts", "asset_contexts", "assets", "forecasts"):
            if candidate in params:
                kwargs[candidate] = args.fleet_contexts
                ctx_matched = True
                break
        if not ctx_matched and accepts_var_kw:
            kwargs["fleet_contexts"] = args.fleet_contexts
            ctx_matched = True

        con_matched = False
        for candidate in ("constraints", "fleet_constraints", "resources", "budget"):
            if candidate in params:
                kwargs[candidate] = args.constraints
                con_matched = True
                break
        if not con_matched and accepts_var_kw:
            kwargs["constraints"] = args.constraints
            con_matched = True

        if args.as_of_valid is not None and ("as_of_valid" in params or accepts_var_kw):
            kwargs["as_of_valid"] = args.as_of_valid
        if args.risk_aversion_lambda is not None and (
            "risk_aversion_lambda" in params or accepts_var_kw
        ):
            kwargs["risk_aversion_lambda"] = args.risk_aversion_lambda

        if not ctx_matched and not con_matched:
            result = fn(args.fleet_contexts, args.constraints)
        else:
            result = _call_with_supported_kwargs(fn, kwargs)
        return _to_jsonable(result), False

    def _tool_propose_action(self, args: ProposeActionArgs) -> tuple[Any, bool]:
        fn = _resolve_method(self.action_engine, ("propose_action",))
        if fn is None:
            return {
                "error": "ActionEngineUnavailable",
                "message": "action_engine lacks propose_action",
            }, True

        expected_tier = ACTION_TIERS[args.action_type]
        call_kwargs: dict[str, Any] = {
            "run_id": args.run_id,
            "action_type": args.action_type,
            "target_object_id": args.target_object_id,
            "payload": args.payload,
            "rationale": args.rationale,
            "citations": args.citations,
            "as_of_valid": args.as_of_valid,
            "proposed_by": "mcp_client",
        }
        if args.captured_versions is not None:
            call_kwargs["captured_versions"] = args.captured_versions

        try:
            proposal = _call_with_supported_kwargs(fn, call_kwargs)
        except ForbiddenActionError as exc:
            _logger.warning(
                "Tier-3 forbidden action '%s' hard-blocked for target %s: %s",
                args.action_type.value,
                args.target_object_id,
                exc,
            )
            return {
                "status": ActionStatus.BLOCKED_FORBIDDEN.value,
                "tier": expected_tier.value,
                "action_type": args.action_type.value,
                "target_object_id": args.target_object_id,
                "error": "ForbiddenActionError",
                "message": str(exc),
            }, True
        except PreconditionError as exc:
            return {
                "status": ActionStatus.REJECTED_PRECONDITION.value,
                "tier": expected_tier.value,
                "action_type": args.action_type.value,
                "target_object_id": args.target_object_id,
                "error": "PreconditionError",
                "message": str(exc),
            }, True
        except StaleVersionError as exc:
            return {
                "status": ActionStatus.REJECTED_STALE_CONFLICT.value,
                "tier": expected_tier.value,
                "action_type": args.action_type.value,
                "target_object_id": args.target_object_id,
                "error": "StaleVersionError",
                "message": str(exc),
            }, True

        serialized = _to_jsonable(proposal)
        status_val = (
            proposal.status.value
            if isinstance(proposal, ActionProposal)
            else str(serialized.get("status", ""))
            if isinstance(serialized, dict)
            else ""
        )

        # Defense-in-depth safety invariant: Tier-3 actions are ALWAYS hard-blocked.
        if expected_tier == BlastRadiusTier.TIER_3_FORBIDDEN:
            if isinstance(serialized, dict) and status_val != ActionStatus.BLOCKED_FORBIDDEN.value:
                serialized["status"] = ActionStatus.BLOCKED_FORBIDDEN.value
                serialized["tier"] = BlastRadiusTier.TIER_3_FORBIDDEN.value
                serialized["verdict_reason"] = serialized.get("verdict_reason") or (
                    f"Tier-3 forbidden action '{args.action_type.value}' is hard-blocked."
                )
            return serialized, True

        # Defense-in-depth safety invariant: Tier-2 actions must never be directly committed via MCP.
        if (
            expected_tier == BlastRadiusTier.TIER_2_HITL
            and status_val == ActionStatus.COMMITTED.value
        ):
            return {
                "error": "SafetyInvariantViolation",
                "status": ActionStatus.STAGED_FOR_APPROVAL.value,
                "action_type": args.action_type.value,
                "message": "Tier-2 actions must be staged for human approval and cannot be directly committed via MCP.",
            }, True

        is_error = status_val in {
            ActionStatus.BLOCKED_FORBIDDEN.value,
            ActionStatus.REJECTED_PRECONDITION.value,
            ActionStatus.REJECTED_STALE_CONFLICT.value,
            ActionStatus.REJECTED_BY_SUPERVISOR.value,
        }
        return serialized, is_error

    def _tool_list_pending_approvals(self, args: ListPendingApprovalsArgs) -> tuple[Any, bool]:
        fn = _resolve_method(
            self.action_engine,
            ("list_pending_approvals", "get_pending_approvals", "list_proposals"),
        )
        if fn is None:
            fn = _resolve_method(
                self.store,
                ("list_pending_approvals", "list_action_proposals", "list_proposals"),
            )
        if fn is None:
            return {
                "error": "ApprovalListingUnavailable",
                "message": "Neither action_engine nor store provides pending approval listing",
            }, True

        raw_result = _call_with_supported_kwargs(
            fn,
            {
                "status": ActionStatus.STAGED_FOR_APPROVAL,
                "run_id": args.run_id,
                "target_object_id": args.target_object_id,
            },
        )
        items = _to_jsonable(raw_result if isinstance(raw_result, list) else [])
        pending: list[dict[str, Any]] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            if item.get("status") != ActionStatus.STAGED_FOR_APPROVAL.value:
                continue
            if args.run_id is not None and item.get("run_id") != args.run_id:
                continue
            if (
                args.target_object_id is not None
                and item.get("target_object_id") != args.target_object_id
            ):
                continue
            pending.append(item)

        return {"count": len(pending), "pending_approvals": pending}, False

    def _tool_replay_audit_run(self, args: ReplayAuditRunArgs) -> tuple[Any, bool]:
        fn = _resolve_method(
            self.store,
            ("replay_run", "replay_audit_run", "get_audit_replay"),
        )
        if fn is None:
            fn = _resolve_method(
                self.action_engine,
                ("replay_run", "replay_audit_run", "get_audit_replay"),
            )
        if fn is not None:
            result = _call_with_supported_kwargs(fn, {"run_id": args.run_id})
            return _to_jsonable(result), False

        # Fallback: assemble deterministic replay trace from store audit events.
        events_fn = _resolve_method(self.store, ("list_audit_events", "get_audit_events"))
        if events_fn is None:
            return {
                "error": "AuditReplayUnavailable",
                "message": "Neither store nor action_engine provides audit replay",
            }, True

        events = _to_jsonable(_call_with_supported_kwargs(events_fn, {"run_id": args.run_id}))
        if isinstance(events, list):
            events = sorted(
                events,
                key=lambda e: (
                    e.get("timestamp_tx", ""),
                    e.get("event_id", ""),
                )
                if isinstance(e, dict)
                else ("", ""),
            )
        return {
            "run_id": args.run_id,
            "event_count": len(events) if isinstance(events, list) else 0,
            "events": events,
        }, False
