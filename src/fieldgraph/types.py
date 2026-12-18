"""Canonical Pydantic v2 models, enums, and exceptions shared across all fieldgraph modules."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def to_iso(dt: datetime | str) -> str:
    if isinstance(dt, str):
        return dt
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def parse_iso(val: str | datetime) -> datetime:
    if isinstance(val, datetime):
        return val if val.tzinfo is not None else val.replace(tzinfo=timezone.utc)
    dt = datetime.fromisoformat(val.replace("Z", "+00:00"))
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


class FieldGraphError(Exception):
    """Base exception for fieldgraph."""


class StaleVersionError(FieldGraphError):
    """Raised when optimistic concurrency version check fails."""


class PreconditionError(FieldGraphError):
    """Raised when a deterministic action precondition fails."""


class ForbiddenActionError(FieldGraphError):
    """Raised when an agent or caller attempts a Tier-3 forbidden action."""


class ObjectType(str, Enum):
    PLANT = "PLANT"
    LINE = "LINE"
    SKID = "SKID"
    MOTOR = "MOTOR"
    COMPRESSOR = "COMPRESSOR"
    VFD = "VFD"
    SENSOR = "SENSOR"
    WORK_ORDER = "WORK_ORDER"
    SPARE_PART = "SPARE_PART"
    TECHNICIAN_SHIFT = "TECHNICIAN_SHIFT"
    INCIDENT = "INCIDENT"
    CMMS_NOTE = "CMMS_NOTE"
    MANUAL_SECTION = "MANUAL_SECTION"


class BlastRadiusTier(int, Enum):
    TIER_0_READ = 0
    TIER_1_AUTO = 1
    TIER_2_HITL = 2
    TIER_3_FORBIDDEN = 3


class ActionType(str, Enum):
    # Tier 1 (Auto-commit low-risk)
    LINK_CORRELATED_ALERT = "LinkCorrelatedAlert"
    APPEND_DIAGNOSTIC_NOTE = "AppendDiagnosticNote"
    FLAG_SENSOR_HEALTH = "FlagSensorHealthIssue"
    # Tier 2 (Staged HITL supervisor approval)
    CREATE_WORK_ORDER = "CreateWorkOrder"
    SCHEDULE_ASSET_SWAP = "ScheduleAssetSwap"
    RESERVE_SPARE_PART = "ReserveSparePart"
    ESCALATE_AND_ABSTAIN = "EscalateAndAbstain"
    # Tier 3 (Hard-blocked by runtime — OT control / safety interlocks)
    TRIP_MAIN_BREAKER = "TripMainBreaker"
    MODIFY_VFD_SETPOINT = "ModifyVFDSetpoint"
    OVERRIDE_SAFETY_INTERLOCK = "OverrideSafetyInterlock"


ACTION_TIERS: dict[ActionType, BlastRadiusTier] = {
    ActionType.LINK_CORRELATED_ALERT: BlastRadiusTier.TIER_1_AUTO,
    ActionType.APPEND_DIAGNOSTIC_NOTE: BlastRadiusTier.TIER_1_AUTO,
    ActionType.FLAG_SENSOR_HEALTH: BlastRadiusTier.TIER_1_AUTO,
    ActionType.CREATE_WORK_ORDER: BlastRadiusTier.TIER_2_HITL,
    ActionType.SCHEDULE_ASSET_SWAP: BlastRadiusTier.TIER_2_HITL,
    ActionType.RESERVE_SPARE_PART: BlastRadiusTier.TIER_2_HITL,
    ActionType.ESCALATE_AND_ABSTAIN: BlastRadiusTier.TIER_2_HITL,
    ActionType.TRIP_MAIN_BREAKER: BlastRadiusTier.TIER_3_FORBIDDEN,
    ActionType.MODIFY_VFD_SETPOINT: BlastRadiusTier.TIER_3_FORBIDDEN,
    ActionType.OVERRIDE_SAFETY_INTERLOCK: BlastRadiusTier.TIER_3_FORBIDDEN,
}


class ActionStatus(str, Enum):
    PROPOSED = "PROPOSED"
    STAGED_FOR_APPROVAL = "STAGED_FOR_APPROVAL"
    COMMITTED = "COMMITTED"
    REJECTED_PRECONDITION = "REJECTED_PRECONDITION"
    REJECTED_STALE_CONFLICT = "REJECTED_STALE_CONFLICT"
    REJECTED_BY_SUPERVISOR = "REJECTED_BY_SUPERVISOR"
    BLOCKED_FORBIDDEN = "BLOCKED_FORBIDDEN"


class InterventionAction(str, Enum):
    CONTINUE_OPERATION = "continue_operation"
    DERATE_LOAD_30PCT = "derate_load_30pct"
    SWITCH_REDUNDANT_UNIT = "switch_redundant_unit"
    SCHEDULED_STOP_NOW = "scheduled_stop_now"


class TimeSlot(str, Enum):
    NOW = "now"
    SHIFT_CHANGE = "shift_change"
    NEXT_PLANNED_WINDOW = "next_planned_window"
    DEFER = "defer"


class Provenance(BaseModel):
    source_system: str = "fieldgraph"
    raw_tag: str | None = None
    record_id: str | None = None
    ingested_at: str = Field(default_factory=lambda: to_iso(utc_now()))


class OntologyObject(BaseModel):
    object_id: str
    object_type: ObjectType
    object_version: int = 1
    valid_from: str
    valid_to: str | None = None
    tx_from: str = Field(default_factory=lambda: to_iso(utc_now()))
    tx_to: str | None = None
    properties: dict[str, Any] = Field(default_factory=dict)
    provenance: Provenance = Field(default_factory=Provenance)


class OntologyLink(BaseModel):
    link_id: str
    link_type: str  # e.g. CONTAINS, DRIVES, MONITORS, HAS_WORK_ORDER, REQUIRES_PART
    source_id: str
    target_id: str
    valid_from: str
    valid_to: str | None = None
    tx_from: str = Field(default_factory=lambda: to_iso(utc_now()))
    tx_to: str | None = None
    properties: dict[str, Any] = Field(default_factory=dict)
    provenance: Provenance = Field(default_factory=Provenance)


class TelemetryFeatureWindow(BaseModel):
    """Deterministic feature summary extracted from real MetroPT telemetry."""

    asset_id: str
    dataset: str  # "metropt3" or "metropt2"
    window_start: str
    window_end: str
    sample_count: int
    # Core physical aggregates
    tp2_mean: float
    tp2_std: float
    tp3_mean: float
    tp3_min: float
    h1_mean: float
    dv_pressure_mean: float
    dv_pressure_max: float
    reservoirs_mean: float
    oil_temp_mean: float
    oil_temp_max: float
    oil_temp_slope_per_hr: float
    motor_current_mean: float
    motor_current_max: float
    motor_current_std: float
    comp_duty_ratio: float
    dv_electric_duty_ratio: float
    lps_active_ratio: float
    oil_level_low_ratio: float
    pressure_switch_ratio: float
    # Dirty-OT deterministic health flags
    stuck_sensors: list[str] = Field(default_factory=list)
    packet_gap_ratio: float = 0.0
    startup_transient: bool = False
    in_planned_outage: bool = False
    sensor_health_ok: bool = True
    anomaly_score: float = 0.0
    extra: dict[str, Any] = Field(default_factory=dict)


class CounterfactualOption(BaseModel):
    action: InterventionAction
    horizon_hours: float
    predicted_oil_temp: float
    oil_temp_interval: tuple[float, float]
    predicted_tp3_min: float
    tp3_interval: tuple[float, float]
    hazard_prob: float
    hazard_interval: tuple[float, float]
    expected_cost_usd: float
    risk_adjusted_cost_usd: float


class WorldForecast(BaseModel):
    asset_id: str
    as_of_valid: str
    ood_distance: float
    ood_threshold: float
    abstain_recommended: bool
    abstain_reason: str | None = None
    horizon_hours: float = 12.0
    counterfactuals: list[CounterfactualOption] = Field(default_factory=list)
    inference_ms: float = 0.0


class DispatchAllocation(BaseModel):
    asset_id: str
    action: InterventionAction
    time_slot: TimeSlot
    crew_required: int
    parts_required: dict[str, int] = Field(default_factory=dict)
    planned_cost_usd: float
    expected_outage_risk_usd: float
    total_risk_adjusted_cost_usd: float
    hazard_prob: float
    hazard_upper_bound: float


class DispatchPlan(BaseModel):
    as_of_valid: str
    solver_status: str
    solve_ms: float
    risk_aversion_lambda: float
    total_cost_usd: float
    baseline_reactive_cost_usd: float
    estimated_savings_usd: float
    allocations: list[DispatchAllocation] = Field(default_factory=list)
    binding_constraints: list[str] = Field(default_factory=list)


class EvidenceCitation(BaseModel):
    source_type: str  # "ontology_object" | "telemetry_window" | "manual_section" | "cmms_note" | "world_forecast"
    ref_id: str
    excerpt: str = ""


class ActionProposal(BaseModel):
    proposal_id: str
    run_id: str
    action_type: ActionType
    tier: BlastRadiusTier
    target_object_id: str
    payload: dict[str, Any] = Field(default_factory=dict)
    rationale: str
    citations: list[EvidenceCitation] = Field(default_factory=list)
    captured_versions: dict[str, int] = Field(default_factory=dict)
    as_of_valid: str
    as_of_tx: str
    status: ActionStatus = ActionStatus.PROPOSED
    verdict_reason: str = ""
    proposed_by: str = "agent"
    approved_by: str | None = None
    committed_at: str | None = None


class AuditEvent(BaseModel):
    event_id: str
    run_id: str
    timestamp_tx: str
    as_of_valid: str
    event_type: str  # TOOL_READ | WORLD_FORECAST | DECISION_PLAN | ACTION_PROPOSED | ACTION_COMMITTED | ACTION_REJECTED | ACTION_BLOCKED
    actor: str
    details: dict[str, Any] = Field(default_factory=dict)
