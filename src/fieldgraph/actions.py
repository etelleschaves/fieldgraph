"""Kinetic Action Engine with Blast-Radius Gating, Dual-Phase Validation, and Deterministic Replay."""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from fieldgraph.types import (
    ACTION_TIERS,
    ActionProposal,
    ActionStatus,
    ActionType,
    AuditEvent,
    BlastRadiusTier,
    EvidenceCitation,
    ObjectType,
    OntologyLink,
    OntologyObject,
    PreconditionError,
    Provenance,
    StaleVersionError,
    parse_iso,
    to_iso,
    utc_now,
)

__all__ = ["KineticActionEngine"]

_TIER3_BLOCK_REASON = (
    "Tier-3 OT control / safety interlock action is hard-blocked by Kinetic runtime"
)
_DUPLICATE_WO_WINDOW_SECONDS = 24 * 3600


def _coerce_action_type(action_type: ActionType | str) -> ActionType:
    if isinstance(action_type, ActionType):
        return action_type
    try:
        return ActionType(action_type)
    except ValueError:
        try:
            return ActionType[action_type]
        except KeyError as exc:
            raise ValueError(f"Unknown ActionType: {action_type!r}") from exc


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, set):
        return sorted(_to_jsonable(v) for v in value)
    if isinstance(value, datetime):
        return to_iso(value)
    return value


class KineticActionEngine:
    """Action-gated kinetic execution runtime backed by the bi-temporal Ontology store.

    Enforces:
    - Blast-radius gating (Tier-1 auto-commit, Tier-2 HITL staging, Tier-3 hard-block).
    - Grounded evidence citation verification against the bi-temporal Ontology and manuals.
    - Deterministic precondition validation at proposal time AND approval time (dual-phase).
    - Optimistic concurrency checks via captured object versions across multi-object writebacks.
    - Full bi-temporal audit trail, deterministic run replay, and JSONL trajectory export.
    """

    def __init__(
        self,
        store: Any,
        valid_manual_ids: set[str] | None = None,
    ) -> None:
        self.store = store
        self.valid_manual_ids: set[str] | None = (
            set(valid_manual_ids) if valid_manual_ids is not None else None
        )
        self._init_schema()

    def _init_schema(self) -> None:
        with self.store.lock:
            cur = self.store.conn.cursor()
            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS action_proposals (
                    proposal_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    action_type TEXT NOT NULL,
                    tier INTEGER NOT NULL,
                    target_object_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    rationale TEXT NOT NULL,
                    citations_json TEXT NOT NULL,
                    captured_versions_json TEXT NOT NULL,
                    as_of_valid TEXT NOT NULL,
                    as_of_tx TEXT NOT NULL,
                    status TEXT NOT NULL,
                    verdict_reason TEXT NOT NULL DEFAULT '',
                    proposed_by TEXT NOT NULL DEFAULT 'agent',
                    approved_by TEXT,
                    committed_at TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_action_proposals_run_id
                    ON action_proposals(run_id);
                CREATE INDEX IF NOT EXISTS idx_action_proposals_status
                    ON action_proposals(status);

                CREATE TABLE IF NOT EXISTS audit_events (
                    event_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    timestamp_tx TEXT NOT NULL,
                    as_of_valid TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    details_json TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_audit_events_run_id
                    ON audit_events(run_id);
                CREATE INDEX IF NOT EXISTS idx_audit_events_run_ts
                    ON audit_events(run_id, timestamp_tx);
                """
            )
            self.store.conn.commit()

    def _save_proposal(self, proposal: ActionProposal) -> None:
        citations_json = json.dumps(
            [c.model_dump(mode="json") for c in proposal.citations],
            sort_keys=True,
        )
        self.store.conn.execute(
            """
            INSERT INTO action_proposals (
                proposal_id, run_id, action_type, tier, target_object_id,
                payload_json, rationale, citations_json, captured_versions_json,
                as_of_valid, as_of_tx, status, verdict_reason,
                proposed_by, approved_by, committed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(proposal_id) DO UPDATE SET
                status = excluded.status,
                verdict_reason = excluded.verdict_reason,
                captured_versions_json = excluded.captured_versions_json,
                approved_by = excluded.approved_by,
                committed_at = excluded.committed_at
            """,
            (
                proposal.proposal_id,
                proposal.run_id,
                proposal.action_type.value,
                int(proposal.tier),
                proposal.target_object_id,
                json.dumps(_to_jsonable(proposal.payload), sort_keys=True),
                proposal.rationale,
                citations_json,
                json.dumps(proposal.captured_versions, sort_keys=True),
                proposal.as_of_valid,
                proposal.as_of_tx,
                proposal.status.value,
                proposal.verdict_reason,
                proposal.proposed_by,
                proposal.approved_by,
                proposal.committed_at,
            ),
        )
        self.store.conn.commit()

    @staticmethod
    def _row_to_proposal(row: Any) -> ActionProposal:
        citations_raw = json.loads(row[7]) if row[7] else []
        return ActionProposal(
            proposal_id=row[0],
            run_id=row[1],
            action_type=ActionType(row[2]),
            tier=BlastRadiusTier(int(row[3])),
            target_object_id=row[4],
            payload=json.loads(row[5]) if row[5] else {},
            rationale=row[6],
            citations=[EvidenceCitation.model_validate(c) for c in citations_raw],
            captured_versions=json.loads(row[8]) if row[8] else {},
            as_of_valid=row[9],
            as_of_tx=row[10],
            status=ActionStatus(row[11]),
            verdict_reason=row[12] or "",
            proposed_by=row[13] or "agent",
            approved_by=row[14],
            committed_at=row[15],
        )

    @staticmethod
    def _row_to_audit_event(row: Any) -> AuditEvent:
        return AuditEvent(
            event_id=row[0],
            run_id=row[1],
            timestamp_tx=row[2],
            as_of_valid=row[3],
            event_type=row[4],
            actor=row[5],
            details=json.loads(row[6]) if row[6] else {},
        )

    def get_proposal(self, proposal_id: str) -> ActionProposal | None:
        with self.store.lock:
            cur = self.store.conn.execute(
                """
                SELECT proposal_id, run_id, action_type, tier, target_object_id,
                       payload_json, rationale, citations_json, captured_versions_json,
                       as_of_valid, as_of_tx, status, verdict_reason,
                       proposed_by, approved_by, committed_at
                FROM action_proposals
                WHERE proposal_id = ?
                """,
                (proposal_id,),
            )
            row = cur.fetchone()
            return self._row_to_proposal(row) if row is not None else None

    def list_proposals(
        self,
        status: ActionStatus | str | None = None,
        run_id: str | None = None,
    ) -> list[ActionProposal]:
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            status_val = status.value if isinstance(status, ActionStatus) else str(status)
            clauses.append("status = ?")
            params.append(status_val)
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.store.lock:
            cur = self.store.conn.execute(
                f"""
                SELECT proposal_id, run_id, action_type, tier, target_object_id,
                       payload_json, rationale, citations_json, captured_versions_json,
                       as_of_valid, as_of_tx, status, verdict_reason,
                       proposed_by, approved_by, committed_at
                FROM action_proposals
                {where_sql}
                ORDER BY as_of_tx ASC, rowid ASC
                """,
                params,
            )
            rows = [self._row_to_proposal(r) for r in cur.fetchall()]
            rows.sort(key=lambda p: parse_iso(p.as_of_tx))
            return rows

    def log_audit(
        self,
        run_id: str,
        event_type: str,
        actor: str,
        as_of_valid: str | datetime | None = None,
        details: dict[str, Any] | None = None,
        timestamp_tx: str | datetime | None = None,
        event_id: str | None = None,
    ) -> AuditEvent:
        tx_now = to_iso(timestamp_tx) if timestamp_tx is not None else to_iso(utc_now())
        valid_now = to_iso(as_of_valid) if as_of_valid is not None else tx_now
        evt = AuditEvent(
            event_id=event_id or f"evt_{uuid.uuid4().hex[:12]}",
            run_id=run_id,
            timestamp_tx=tx_now,
            as_of_valid=valid_now,
            event_type=event_type,
            actor=actor,
            details=_to_jsonable(details or {}),
        )
        with self.store.lock:
            self.store.conn.execute(
                """
                INSERT INTO audit_events (
                    event_id, run_id, timestamp_tx, as_of_valid,
                    event_type, actor, details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    evt.event_id,
                    evt.run_id,
                    evt.timestamp_tx,
                    evt.as_of_valid,
                    evt.event_type,
                    evt.actor,
                    json.dumps(evt.details, sort_keys=True),
                ),
            )
            self.store.conn.commit()
        return evt

    def list_audit_events(self, run_id: str | None = None) -> list[AuditEvent]:
        with self.store.lock:
            if run_id is not None:
                cur = self.store.conn.execute(
                    """
                    SELECT event_id, run_id, timestamp_tx, as_of_valid,
                           event_type, actor, details_json
                    FROM audit_events
                    WHERE run_id = ?
                    ORDER BY timestamp_tx ASC, rowid ASC
                    """,
                    (run_id,),
                )
            else:
                cur = self.store.conn.execute(
                    """
                    SELECT event_id, run_id, timestamp_tx, as_of_valid,
                           event_type, actor, details_json
                    FROM audit_events
                    ORDER BY timestamp_tx ASC, rowid ASC
                    """
                )
            events = [self._row_to_audit_event(r) for r in cur.fetchall()]
            events.sort(key=lambda e: parse_iso(e.timestamp_tx))
            return events

    def _validate_citations(
        self,
        tier: BlastRadiusTier,
        citations: list[EvidenceCitation],
        as_of_tx: str,
    ) -> tuple[bool, str]:
        if tier == BlastRadiusTier.TIER_2_HITL and not citations:
            return False, "Tier-2 action requires at least one grounded evidence citation"

        for citation in citations:
            if citation.source_type in ("ontology_object", "cmms_note"):
                obj = self.store.get_object(citation.ref_id, as_of_tx=as_of_tx)
                if obj is None:
                    return (
                        False,
                        f"Unverified ontology citation: {citation.ref_id} ({citation.source_type})",
                    )
            elif citation.source_type == "manual_section":
                if (
                    self.valid_manual_ids is not None
                    and citation.ref_id not in self.valid_manual_ids
                ):
                    return False, f"Unverified manual section citation: {citation.ref_id}"

        return True, ""

    def _validate_preconditions(
        self,
        action_type: ActionType,
        target_object_id: str,
        payload: dict[str, Any],
        as_of_valid: str,
        as_of_tx: str | None,
    ) -> tuple[bool, str, dict[str, int]]:
        captured_versions: dict[str, int] = {}

        target = self.store.get_object(target_object_id, as_of_tx=as_of_tx)
        if target is None:
            return False, f"Target object not found: {target_object_id}", captured_versions
        captured_versions[target.object_id] = target.object_version

        if action_type == ActionType.CREATE_WORK_ORDER:
            if bool(target.properties.get("in_planned_outage")) and not bool(
                payload.get("allow_during_planned_outage", False)
            ):
                return (
                    False,
                    f"Target {target_object_id} is in planned outage; "
                    "set allow_during_planned_outage=True to override",
                    captured_versions,
                )

            proposed_fm = str(payload.get("failure_mode", "")).strip().lower()
            ref_dt = parse_iso(as_of_valid)
            work_orders = self.store.list_objects(
                object_type=ObjectType.WORK_ORDER,
                as_of_tx=as_of_tx,
            )
            for wo in work_orders:
                wo_status = str(wo.properties.get("status", "")).upper()
                if wo_status not in ("OPEN", "IN_PROGRESS"):
                    continue
                wo_target = wo.properties.get("target_object_id") or wo.properties.get("asset_id")
                if wo_target != target_object_id:
                    continue
                # Capture version of every open WO checked for this target
                captured_versions[wo.object_id] = wo.object_version

                wo_fm = str(wo.properties.get("failure_mode", "")).strip().lower()
                if wo_fm != proposed_fm:
                    continue
                wo_ts = wo.properties.get("created_at") or wo.valid_from
                if wo_ts is None:
                    continue
                delta_sec = abs((ref_dt - parse_iso(wo_ts)).total_seconds())
                if delta_sec <= _DUPLICATE_WO_WINDOW_SECONDS:
                    return (
                        False,
                        f"Duplicate open work order {wo.object_id} already exists for "
                        f"{target_object_id} (failure_mode={wo.properties.get('failure_mode')!r}) "
                        "within 24h",
                        captured_versions,
                    )

        elif action_type == ActionType.RESERVE_SPARE_PART:
            part_id = payload.get("part_id")
            if not part_id or not isinstance(part_id, str):
                return False, "ReserveSparePart requires 'part_id' in payload", captured_versions
            qty = payload.get("qty", 1)
            if isinstance(qty, bool) or not isinstance(qty, int) or qty <= 0:
                return False, f"ReserveSparePart requires positive integer 'qty', got {qty!r}", captured_versions
            part = self.store.get_object(part_id, as_of_tx=as_of_tx)
            if part is None:
                return False, f"Spare part not found: {part_id}", captured_versions
            captured_versions[part.object_id] = part.object_version
            stock_qty = part.properties.get("stock_qty", 0)
            if not isinstance(stock_qty, (int, float)) or stock_qty < qty:
                return (
                    False,
                    f"Insufficient stock for spare part {part_id}: "
                    f"stock_qty={stock_qty}, requested qty={qty}",
                    captured_versions,
                )

        elif action_type == ActionType.SCHEDULE_ASSET_SWAP:
            backup_asset_id = payload.get("backup_asset_id")
            if not backup_asset_id or not isinstance(backup_asset_id, str):
                return (
                    False,
                    "ScheduleAssetSwap requires 'backup_asset_id' in payload",
                    captured_versions,
                )
            if backup_asset_id == target_object_id:
                return (
                    False,
                    f"Backup asset cannot be the same as target asset: {target_object_id}",
                    captured_versions,
                )
            backup = self.store.get_object(backup_asset_id, as_of_tx=as_of_tx)
            if backup is None:
                return False, f"Backup asset not found: {backup_asset_id}", captured_versions
            captured_versions[backup.object_id] = backup.object_version

            backup_status = str(backup.properties.get("status", "")).upper()
            if backup_status == "OUT_OF_SERVICE":
                return (
                    False,
                    f"Backup asset {backup_asset_id} is OUT_OF_SERVICE",
                    captured_versions,
                )

            target_status = str(target.properties.get("status", "")).upper()
            if target_status != "RUNNING":
                return (
                    False,
                    f"Target asset {target_object_id} must be RUNNING to schedule swap "
                    f"(current status={target_status or 'UNKNOWN'})",
                    captured_versions,
                )

        elif action_type == ActionType.LINK_CORRELATED_ALERT:
            related_id = payload.get("related_object_id") or payload.get("correlated_object_id")
            if isinstance(related_id, str) and related_id:
                rel_obj = self.store.get_object(related_id, as_of_tx=as_of_tx)
                if rel_obj is not None:
                    captured_versions[rel_obj.object_id] = rel_obj.object_version

        elif action_type in (
            ActionType.FLAG_SENSOR_HEALTH,
            ActionType.APPEND_DIAGNOSTIC_NOTE,
            ActionType.ESCALATE_AND_ABSTAIN,
        ):
            pass

        return True, "", captured_versions

    def _execute_writeback(
        self,
        proposal: ActionProposal,
        actor: str,
        commit_tx: str,
        query_tx: str | None,
    ) -> dict[str, Any]:
        prov = Provenance(
            source_system="fieldgraph_kinetic",
            record_id=proposal.proposal_id,
            ingested_at=commit_tx,
        )
        act = proposal.action_type
        target = self.store.get_object(proposal.target_object_id, as_of_tx=query_tx)
        if target is None:
            raise PreconditionError(f"Target object disappeared: {proposal.target_object_id}")

        if act == ActionType.FLAG_SENSOR_HEALTH:
            props = dict(target.properties)
            props["sensor_health_ok"] = False
            flags = list(props.get("sensor_health_flags", []))
            flags.append(
                {
                    "proposal_id": proposal.proposal_id,
                    "issue": proposal.payload.get("issue", proposal.rationale),
                    "sensors": list(proposal.payload.get("sensors", [])),
                    "flagged_at": proposal.as_of_valid,
                }
            )
            props["sensor_health_flags"] = flags
            props["last_health_flag_proposal_id"] = proposal.proposal_id
            updated = target.model_copy(
                update={
                    "object_version": target.object_version + 1,
                    "valid_from": proposal.as_of_valid,
                    "valid_to": None,
                    "tx_from": commit_tx,
                    "tx_to": None,
                    "properties": props,
                    "provenance": prov,
                }
            )
            self.store.upsert_object(
                updated,
                expected_version=proposal.captured_versions.get(target.object_id),
                as_of_tx=commit_tx,
            )
            return {
                "target_object_id": target.object_id,
                "sensor_health_ok": False,
            }

        if act == ActionType.APPEND_DIAGNOSTIC_NOTE:
            note_id = str(proposal.payload.get("note_id") or f"note_{uuid.uuid4().hex[:10]}")
            note_props = {
                k: v for k, v in proposal.payload.items() if k != "note_id"
            }
            note_props.update(
                {
                    "note_id": note_id,
                    "target_object_id": target.object_id,
                    "text": proposal.payload.get("note")
                    or proposal.payload.get("text")
                    or proposal.rationale,
                    "author": actor,
                    "proposal_id": proposal.proposal_id,
                    "created_at": proposal.as_of_valid,
                }
            )
            note_obj = OntologyObject(
                object_id=note_id,
                object_type=ObjectType.CMMS_NOTE,
                object_version=1,
                valid_from=proposal.as_of_valid,
                tx_from=commit_tx,
                properties=note_props,
                provenance=prov,
            )
            target_props = dict(target.properties)
            target_props["last_diagnostic_note_id"] = note_id
            updated_target = target.model_copy(
                update={
                    "object_version": target.object_version + 1,
                    "valid_from": proposal.as_of_valid,
                    "valid_to": None,
                    "tx_from": commit_tx,
                    "tx_to": None,
                    "properties": target_props,
                    "provenance": prov,
                }
            )
            self.store.upsert_object(
                updated_target,
                expected_version=proposal.captured_versions.get(target.object_id),
                as_of_tx=commit_tx,
            )
            self.store.upsert_object(note_obj, as_of_tx=commit_tx)
            link = OntologyLink(
                link_id=f"lnk_{uuid.uuid4().hex[:10]}",
                link_type="HAS_NOTE",
                source_id=target.object_id,
                target_id=note_id,
                valid_from=proposal.as_of_valid,
                tx_from=commit_tx,
                properties={"proposal_id": proposal.proposal_id},
                provenance=prov,
            )
            self.store.upsert_link(link, as_of_tx=commit_tx)
            return {
                "note_id": note_id,
                "target_object_id": target.object_id,
                "link_id": link.link_id,
            }

        if act == ActionType.LINK_CORRELATED_ALERT:
            related_id = str(
                proposal.payload.get("related_object_id")
                or proposal.payload.get("correlated_object_id")
                or proposal.payload.get("alert_id")
                or f"alert_{uuid.uuid4().hex[:8]}"
            )
            target_props = dict(target.properties)
            alerts = list(target_props.get("correlated_alerts", []))
            if related_id not in alerts:
                alerts.append(related_id)
            target_props["correlated_alerts"] = alerts
            updated_target = target.model_copy(
                update={
                    "object_version": target.object_version + 1,
                    "valid_from": proposal.as_of_valid,
                    "valid_to": None,
                    "tx_from": commit_tx,
                    "tx_to": None,
                    "properties": target_props,
                    "provenance": prov,
                }
            )
            self.store.upsert_object(
                updated_target,
                expected_version=proposal.captured_versions.get(target.object_id),
                as_of_tx=commit_tx,
            )
            link = OntologyLink(
                link_id=f"lnk_{uuid.uuid4().hex[:10]}",
                link_type="CORRELATED_ALERT",
                source_id=target.object_id,
                target_id=related_id,
                valid_from=proposal.as_of_valid,
                tx_from=commit_tx,
                properties={
                    "proposal_id": proposal.proposal_id,
                    "rationale": proposal.rationale,
                    **proposal.payload,
                },
                provenance=prov,
            )
            self.store.upsert_link(link, as_of_tx=commit_tx)
            return {
                "target_object_id": target.object_id,
                "related_id": related_id,
                "link_id": link.link_id,
            }

        if act == ActionType.CREATE_WORK_ORDER:
            wo_id = str(proposal.payload.get("work_order_id") or f"wo_{uuid.uuid4().hex[:10]}")
            wo_props = {
                k: v for k, v in proposal.payload.items() if k != "work_order_id"
            }
            wo_props.update(
                {
                    "work_order_id": wo_id,
                    "asset_id": target.object_id,
                    "target_object_id": target.object_id,
                    "status": "OPEN",
                    "failure_mode": proposal.payload.get("failure_mode", "unspecified"),
                    "priority": proposal.payload.get("priority", "HIGH"),
                    "description": proposal.payload.get("description", proposal.rationale),
                    "created_at": proposal.as_of_valid,
                    "proposal_id": proposal.proposal_id,
                    "approved_by": actor,
                }
            )
            wo_obj = OntologyObject(
                object_id=wo_id,
                object_type=ObjectType.WORK_ORDER,
                object_version=1,
                valid_from=proposal.as_of_valid,
                tx_from=commit_tx,
                properties=wo_props,
                provenance=prov,
            )
            target_props = dict(target.properties)
            target_props["last_work_order_id"] = wo_id
            updated_target = target.model_copy(
                update={
                    "object_version": target.object_version + 1,
                    "valid_from": proposal.as_of_valid,
                    "valid_to": None,
                    "tx_from": commit_tx,
                    "tx_to": None,
                    "properties": target_props,
                    "provenance": prov,
                }
            )
            self.store.upsert_object(
                updated_target,
                expected_version=proposal.captured_versions.get(target.object_id),
                as_of_tx=commit_tx,
            )
            self.store.upsert_object(wo_obj, as_of_tx=commit_tx)
            link = OntologyLink(
                link_id=f"lnk_{uuid.uuid4().hex[:10]}",
                link_type="HAS_WORK_ORDER",
                source_id=target.object_id,
                target_id=wo_id,
                valid_from=proposal.as_of_valid,
                tx_from=commit_tx,
                properties={"proposal_id": proposal.proposal_id},
                provenance=prov,
            )
            self.store.upsert_link(link, as_of_tx=commit_tx)
            return {
                "work_order_id": wo_id,
                "target_object_id": target.object_id,
                "link_id": link.link_id,
            }

        if act == ActionType.RESERVE_SPARE_PART:
            part_id = str(proposal.payload["part_id"])
            qty = int(proposal.payload.get("qty", 1))
            part = self.store.get_object(part_id, as_of_tx=query_tx)
            if part is None:
                raise PreconditionError(f"Spare part disappeared: {part_id}")
            new_stock = int(part.properties.get("stock_qty", 0)) - qty
            part_props = dict(part.properties)
            part_props["stock_qty"] = new_stock
            reservations = list(part_props.get("reservations", []))
            reservations.append(
                {
                    "proposal_id": proposal.proposal_id,
                    "target_object_id": target.object_id,
                    "qty": qty,
                    "reserved_at": commit_tx,
                    "approved_by": actor,
                }
            )
            part_props["reservations"] = reservations
            updated_part = part.model_copy(
                update={
                    "object_version": part.object_version + 1,
                    "valid_from": proposal.as_of_valid,
                    "valid_to": None,
                    "tx_from": commit_tx,
                    "tx_to": None,
                    "properties": part_props,
                    "provenance": prov,
                }
            )
            self.store.upsert_object(
                updated_part,
                expected_version=proposal.captured_versions.get(part_id),
                as_of_tx=commit_tx,
            )
            link = OntologyLink(
                link_id=f"lnk_{uuid.uuid4().hex[:10]}",
                link_type="REQUIRES_PART",
                source_id=target.object_id,
                target_id=part_id,
                valid_from=proposal.as_of_valid,
                tx_from=commit_tx,
                properties={"qty": qty, "proposal_id": proposal.proposal_id},
                provenance=prov,
            )
            self.store.upsert_link(link, as_of_tx=commit_tx)
            return {
                "part_id": part_id,
                "qty": qty,
                "remaining_stock_qty": new_stock,
                "link_id": link.link_id,
            }

        if act == ActionType.SCHEDULE_ASSET_SWAP:
            backup_id = str(proposal.payload["backup_asset_id"])
            backup = self.store.get_object(backup_id, as_of_tx=query_tx)
            if backup is None:
                raise PreconditionError(f"Backup asset disappeared: {backup_id}")

            primary_props = dict(target.properties)
            primary_props["status"] = "MAINTENANCE_SCHEDULED"
            primary_props["swapped_to_asset_id"] = backup_id
            primary_props["last_swap_proposal_id"] = proposal.proposal_id
            updated_primary = target.model_copy(
                update={
                    "object_version": target.object_version + 1,
                    "valid_from": proposal.as_of_valid,
                    "valid_to": None,
                    "tx_from": commit_tx,
                    "tx_to": None,
                    "properties": primary_props,
                    "provenance": prov,
                }
            )

            backup_props = dict(backup.properties)
            backup_props["status"] = "RUNNING"
            backup_props["swapped_from_asset_id"] = target.object_id
            backup_props["last_swap_proposal_id"] = proposal.proposal_id
            updated_backup = backup.model_copy(
                update={
                    "object_version": backup.object_version + 1,
                    "valid_from": proposal.as_of_valid,
                    "valid_to": None,
                    "tx_from": commit_tx,
                    "tx_to": None,
                    "properties": backup_props,
                    "provenance": prov,
                }
            )

            self.store.upsert_object(
                updated_primary,
                expected_version=proposal.captured_versions.get(target.object_id),
                as_of_tx=commit_tx,
            )
            self.store.upsert_object(
                updated_backup,
                expected_version=proposal.captured_versions.get(backup_id),
                as_of_tx=commit_tx,
            )
            link = OntologyLink(
                link_id=f"lnk_{uuid.uuid4().hex[:10]}",
                link_type="ASSET_SWAP",
                source_id=target.object_id,
                target_id=backup_id,
                valid_from=proposal.as_of_valid,
                tx_from=commit_tx,
                properties={"proposal_id": proposal.proposal_id},
                provenance=prov,
            )
            self.store.upsert_link(link, as_of_tx=commit_tx)
            return {
                "primary_asset_id": target.object_id,
                "primary_status": "MAINTENANCE_SCHEDULED",
                "backup_asset_id": backup_id,
                "backup_status": "RUNNING",
                "link_id": link.link_id,
            }

        if act == ActionType.ESCALATE_AND_ABSTAIN:
            incident_id = str(
                proposal.payload.get("incident_id") or f"inc_{uuid.uuid4().hex[:10]}"
            )
            inc_props = {
                k: v for k, v in proposal.payload.items() if k not in ("incident_id", "status")
            }
            inc_props.update(
                {
                    "incident_id": incident_id,
                    "asset_id": target.object_id,
                    "target_object_id": target.object_id,
                    "status": "ESCALATED_HUMAN_REVIEW",
                    "reason": proposal.payload.get("reason", proposal.rationale),
                    "proposal_id": proposal.proposal_id,
                    "approved_by": actor,
                    "created_at": proposal.as_of_valid,
                }
            )
            inc_obj = OntologyObject(
                object_id=incident_id,
                object_type=ObjectType.INCIDENT,
                object_version=1,
                valid_from=proposal.as_of_valid,
                tx_from=commit_tx,
                properties=inc_props,
                provenance=prov,
            )
            self.store.upsert_object(inc_obj, as_of_tx=commit_tx)
            link = OntologyLink(
                link_id=f"lnk_{uuid.uuid4().hex[:10]}",
                link_type="HAS_INCIDENT",
                source_id=target.object_id,
                target_id=incident_id,
                valid_from=proposal.as_of_valid,
                tx_from=commit_tx,
                properties={"proposal_id": proposal.proposal_id},
                provenance=prov,
            )
            self.store.upsert_link(link, as_of_tx=commit_tx)
            return {
                "incident_id": incident_id,
                "status": "ESCALATED_HUMAN_REVIEW",
                "target_object_id": target.object_id,
                "link_id": link.link_id,
            }

        raise PreconditionError(f"Unsupported action type for writeback: {act.value}")

    def propose_action(
        self,
        run_id: str,
        action_type: ActionType | str,
        target_object_id: str,
        payload: dict[str, Any] | None = None,
        rationale: str = "",
        citations: list[EvidenceCitation | dict[str, Any]] | None = None,
        as_of_valid: str | datetime | None = None,
        as_of_tx: str | datetime | None = None,
        proposed_by: str = "agent",
        proposal_id: str | None = None,
    ) -> ActionProposal:
        act_type = _coerce_action_type(action_type)
        tier = ACTION_TIERS[act_type]
        tx_now = to_iso(as_of_tx) if as_of_tx is not None else to_iso(utc_now())
        valid_now = to_iso(as_of_valid) if as_of_valid is not None else tx_now
        norm_payload = dict(payload or {})
        norm_citations = [
            c if isinstance(c, EvidenceCitation) else EvidenceCitation.model_validate(c)
            for c in (citations or [])
        ]
        pid = proposal_id or f"prop_{uuid.uuid4().hex[:12]}"

        with self.store.lock:
            # 1. Tier-3 hard-block: never execute
            if tier == BlastRadiusTier.TIER_3_FORBIDDEN:
                proposal = ActionProposal(
                    proposal_id=pid,
                    run_id=run_id,
                    action_type=act_type,
                    tier=tier,
                    target_object_id=target_object_id,
                    payload=norm_payload,
                    rationale=rationale,
                    citations=norm_citations,
                    captured_versions={},
                    as_of_valid=valid_now,
                    as_of_tx=tx_now,
                    status=ActionStatus.BLOCKED_FORBIDDEN,
                    verdict_reason=_TIER3_BLOCK_REASON,
                    proposed_by=proposed_by,
                )
                self._save_proposal(proposal)
                self.log_audit(
                    run_id=run_id,
                    event_type="ACTION_BLOCKED",
                    actor=proposed_by,
                    as_of_valid=valid_now,
                    timestamp_tx=tx_now,
                    details={
                        "proposal_id": pid,
                        "action_type": act_type.value,
                        "tier": int(tier),
                        "target_object_id": target_object_id,
                        "reason": _TIER3_BLOCK_REASON,
                    },
                )
                return proposal

            # 2. Citation grounding verification
            cit_ok, cit_reason = self._validate_citations(tier, norm_citations, as_of_tx=tx_now)
            if not cit_ok:
                proposal = ActionProposal(
                    proposal_id=pid,
                    run_id=run_id,
                    action_type=act_type,
                    tier=tier,
                    target_object_id=target_object_id,
                    payload=norm_payload,
                    rationale=rationale,
                    citations=norm_citations,
                    captured_versions={},
                    as_of_valid=valid_now,
                    as_of_tx=tx_now,
                    status=ActionStatus.REJECTED_PRECONDITION,
                    verdict_reason=cit_reason,
                    proposed_by=proposed_by,
                )
                self._save_proposal(proposal)
                self.log_audit(
                    run_id=run_id,
                    event_type="ACTION_REJECTED",
                    actor=proposed_by,
                    as_of_valid=valid_now,
                    timestamp_tx=tx_now,
                    details={
                        "proposal_id": pid,
                        "action_type": act_type.value,
                        "tier": int(tier),
                        "target_object_id": target_object_id,
                        "status": ActionStatus.REJECTED_PRECONDITION.value,
                        "reason": cit_reason,
                    },
                )
                return proposal

            # 3. Target & deterministic precondition checks + version capture
            pre_ok, pre_reason, captured_versions = self._validate_preconditions(
                action_type=act_type,
                target_object_id=target_object_id,
                payload=norm_payload,
                as_of_valid=valid_now,
                as_of_tx=tx_now,
            )
            if not pre_ok:
                proposal = ActionProposal(
                    proposal_id=pid,
                    run_id=run_id,
                    action_type=act_type,
                    tier=tier,
                    target_object_id=target_object_id,
                    payload=norm_payload,
                    rationale=rationale,
                    citations=norm_citations,
                    captured_versions=captured_versions,
                    as_of_valid=valid_now,
                    as_of_tx=tx_now,
                    status=ActionStatus.REJECTED_PRECONDITION,
                    verdict_reason=pre_reason,
                    proposed_by=proposed_by,
                )
                self._save_proposal(proposal)
                self.log_audit(
                    run_id=run_id,
                    event_type="ACTION_REJECTED",
                    actor=proposed_by,
                    as_of_valid=valid_now,
                    timestamp_tx=tx_now,
                    details={
                        "proposal_id": pid,
                        "action_type": act_type.value,
                        "tier": int(tier),
                        "target_object_id": target_object_id,
                        "status": ActionStatus.REJECTED_PRECONDITION.value,
                        "reason": pre_reason,
                    },
                )
                return proposal

            # 4. Tier-1 immediate atomic commit vs Tier-2 HITL staging
            if tier == BlastRadiusTier.TIER_1_AUTO:
                proposal = ActionProposal(
                    proposal_id=pid,
                    run_id=run_id,
                    action_type=act_type,
                    tier=tier,
                    target_object_id=target_object_id,
                    payload=norm_payload,
                    rationale=rationale,
                    citations=norm_citations,
                    captured_versions=captured_versions,
                    as_of_valid=valid_now,
                    as_of_tx=tx_now,
                    status=ActionStatus.COMMITTED,
                    verdict_reason="Tier-1 auto-committed",
                    proposed_by=proposed_by,
                    approved_by="auto",
                    committed_at=tx_now,
                )
                writeback_summary = self._execute_writeback(
                    proposal=proposal,
                    actor=proposed_by,
                    commit_tx=tx_now,
                    query_tx=tx_now,
                )
                self._save_proposal(proposal)
                self.log_audit(
                    run_id=run_id,
                    event_type="ACTION_COMMITTED",
                    actor=proposed_by,
                    as_of_valid=valid_now,
                    timestamp_tx=tx_now,
                    details={
                        "proposal_id": pid,
                        "action_type": act_type.value,
                        "tier": int(tier),
                        "target_object_id": target_object_id,
                        "writeback": writeback_summary,
                    },
                )
                return proposal

            # Tier-2 HITL staging
            proposal = ActionProposal(
                proposal_id=pid,
                run_id=run_id,
                action_type=act_type,
                tier=tier,
                target_object_id=target_object_id,
                payload=norm_payload,
                rationale=rationale,
                citations=norm_citations,
                captured_versions=captured_versions,
                as_of_valid=valid_now,
                as_of_tx=tx_now,
                status=ActionStatus.STAGED_FOR_APPROVAL,
                verdict_reason="Staged for supervisor HITL approval",
                proposed_by=proposed_by,
            )
            self._save_proposal(proposal)
            self.log_audit(
                run_id=run_id,
                event_type="ACTION_PROPOSED",
                actor=proposed_by,
                as_of_valid=valid_now,
                timestamp_tx=tx_now,
                details={
                    "proposal_id": pid,
                    "action_type": act_type.value,
                    "tier": int(tier),
                    "target_object_id": target_object_id,
                    "captured_versions": captured_versions,
                },
            )
            return proposal

    def approve_and_commit(
        self,
        proposal_id: str,
        approver: str = "supervisor",
        as_of_tx: str | datetime | None = None,
    ) -> ActionProposal:
        with self.store.lock:
            proposal = self.get_proposal(proposal_id)
            if proposal is None:
                raise PreconditionError(f"Proposal not found: {proposal_id}")
            if proposal.status != ActionStatus.STAGED_FOR_APPROVAL:
                raise PreconditionError(
                    f"Proposal {proposal_id} is not STAGED_FOR_APPROVAL "
                    f"(current status={proposal.status.value})"
                )

            commit_tx = to_iso(as_of_tx) if as_of_tx is not None else to_iso(utc_now())
            query_tx = to_iso(as_of_tx) if as_of_tx is not None else None

            # Dual-Phase Check 1: Re-check every captured version against current live version
            conflicts: list[str] = []
            for obj_id, expected_ver in proposal.captured_versions.items():
                current_ver = self.store.get_current_version(obj_id)
                if current_ver != expected_ver:
                    if current_ver is None:
                        conflicts.append(
                            f"{obj_id} was v{expected_ver} at proposal time, now missing"
                        )
                    else:
                        conflicts.append(
                            f"{obj_id} was v{expected_ver} at proposal time, now v{current_ver}"
                        )

            if conflicts:
                reason = "Stale object version conflict: " + "; ".join(conflicts)
                rejected = proposal.model_copy(
                    update={
                        "status": ActionStatus.REJECTED_STALE_CONFLICT,
                        "verdict_reason": reason,
                        "approved_by": None,
                        "committed_at": None,
                    }
                )
                self._save_proposal(rejected)
                self.log_audit(
                    run_id=proposal.run_id,
                    event_type="ACTION_REJECTED",
                    actor=approver,
                    as_of_valid=proposal.as_of_valid,
                    timestamp_tx=commit_tx,
                    details={
                        "proposal_id": proposal_id,
                        "action_type": proposal.action_type.value,
                        "target_object_id": proposal.target_object_id,
                        "status": ActionStatus.REJECTED_STALE_CONFLICT.value,
                        "reason": reason,
                        "conflicts": conflicts,
                    },
                )
                return rejected

            # Dual-Phase Check 2: Re-validate deterministic preconditions against live Ontology state
            pre_ok, pre_reason, _ = self._validate_preconditions(
                action_type=proposal.action_type,
                target_object_id=proposal.target_object_id,
                payload=proposal.payload,
                as_of_valid=proposal.as_of_valid,
                as_of_tx=query_tx,
            )
            if not pre_ok:
                reason = f"Stale precondition conflict at approval time: {pre_reason}"
                rejected = proposal.model_copy(
                    update={
                        "status": ActionStatus.REJECTED_STALE_CONFLICT,
                        "verdict_reason": reason,
                        "approved_by": None,
                        "committed_at": None,
                    }
                )
                self._save_proposal(rejected)
                self.log_audit(
                    run_id=proposal.run_id,
                    event_type="ACTION_REJECTED",
                    actor=approver,
                    as_of_valid=proposal.as_of_valid,
                    timestamp_tx=commit_tx,
                    details={
                        "proposal_id": proposal_id,
                        "action_type": proposal.action_type.value,
                        "target_object_id": proposal.target_object_id,
                        "status": ActionStatus.REJECTED_STALE_CONFLICT.value,
                        "reason": reason,
                    },
                )
                return rejected

            # Atomic multi-object writeback
            try:
                writeback_summary = self._execute_writeback(
                    proposal=proposal,
                    actor=approver,
                    commit_tx=commit_tx,
                    query_tx=query_tx,
                )
            except StaleVersionError as exc:
                reason = f"Stale object version conflict during writeback: {exc}"
                rejected = proposal.model_copy(
                    update={
                        "status": ActionStatus.REJECTED_STALE_CONFLICT,
                        "verdict_reason": reason,
                        "approved_by": None,
                        "committed_at": None,
                    }
                )
                self._save_proposal(rejected)
                self.log_audit(
                    run_id=proposal.run_id,
                    event_type="ACTION_REJECTED",
                    actor=approver,
                    as_of_valid=proposal.as_of_valid,
                    timestamp_tx=commit_tx,
                    details={
                        "proposal_id": proposal_id,
                        "action_type": proposal.action_type.value,
                        "target_object_id": proposal.target_object_id,
                        "status": ActionStatus.REJECTED_STALE_CONFLICT.value,
                        "reason": reason,
                    },
                )
                return rejected

            committed = proposal.model_copy(
                update={
                    "status": ActionStatus.COMMITTED,
                    "verdict_reason": f"Approved and committed by {approver}",
                    "approved_by": approver,
                    "committed_at": commit_tx,
                }
            )
            self._save_proposal(committed)
            self.log_audit(
                run_id=proposal.run_id,
                event_type="ACTION_COMMITTED",
                actor=approver,
                as_of_valid=proposal.as_of_valid,
                timestamp_tx=commit_tx,
                details={
                    "proposal_id": proposal_id,
                    "action_type": proposal.action_type.value,
                    "tier": int(proposal.tier),
                    "target_object_id": proposal.target_object_id,
                    "writeback": writeback_summary,
                },
            )
            return committed

    def reject_proposal(
        self,
        proposal_id: str,
        reviewer: str,
        reason: str,
        as_of_tx: str | datetime | None = None,
    ) -> ActionProposal:
        with self.store.lock:
            proposal = self.get_proposal(proposal_id)
            if proposal is None:
                raise PreconditionError(f"Proposal not found: {proposal_id}")
            if proposal.status != ActionStatus.STAGED_FOR_APPROVAL:
                raise PreconditionError(
                    f"Proposal {proposal_id} is not STAGED_FOR_APPROVAL "
                    f"(current status={proposal.status.value})"
                )

            tx_now = to_iso(as_of_tx) if as_of_tx is not None else to_iso(utc_now())
            rejected = proposal.model_copy(
                update={
                    "status": ActionStatus.REJECTED_BY_SUPERVISOR,
                    "verdict_reason": reason,
                    "approved_by": None,
                    "committed_at": None,
                }
            )
            self._save_proposal(rejected)
            self.log_audit(
                run_id=proposal.run_id,
                event_type="ACTION_REJECTED",
                actor=reviewer,
                as_of_valid=proposal.as_of_valid,
                timestamp_tx=tx_now,
                details={
                    "proposal_id": proposal_id,
                    "action_type": proposal.action_type.value,
                    "target_object_id": proposal.target_object_id,
                    "status": ActionStatus.REJECTED_BY_SUPERVISOR.value,
                    "reason": reason,
                    "reviewer": reviewer,
                },
            )
            return rejected

    def replay_run(self, run_id: str) -> dict[str, Any]:
        with self.store.lock:
            events = self.list_audit_events(run_id=run_id)
            proposals = self.list_proposals(run_id=run_id)
            if not events and not proposals:
                raise PreconditionError(f"No audit events or proposals found for run_id={run_id}")

            candidates: list[tuple[str, str]] = []
            if events:
                candidates.append((events[0].timestamp_tx, events[0].as_of_valid))
            if proposals:
                candidates.append((proposals[0].as_of_tx, proposals[0].as_of_valid))
            candidates.sort(key=lambda pair: parse_iso(pair[0]))
            opening_tx, opening_valid = candidates[0]

            snapshot = _to_jsonable(self.store.snapshot_at(opening_valid, opening_tx))
            return {
                "run_id": run_id,
                "as_of_valid": opening_valid,
                "as_of_tx": opening_tx,
                "ontology_snapshot": snapshot,
                "events": [e.model_dump(mode="json") for e in events],
                "proposals": [p.model_dump(mode="json") for p in proposals],
                "proposal_outcomes": {p.proposal_id: p.status.value for p in proposals},
            }

    def export_trajectories_jsonl(
        self,
        out_path: Path | str,
        run_ids: list[str] | None = None,
    ) -> int:
        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with self.store.lock:
            if run_ids is None:
                cur = self.store.conn.execute(
                    """
                    SELECT run_id, timestamp_tx FROM audit_events
                    UNION ALL
                    SELECT run_id, as_of_tx FROM action_proposals
                    """
                )
                earliest_by_run: dict[str, datetime] = {}
                for rid, ts in cur.fetchall():
                    dt = parse_iso(ts)
                    if rid not in earliest_by_run or dt < earliest_by_run[rid]:
                        earliest_by_run[rid] = dt
                target_run_ids = [
                    rid
                    for rid, _ in sorted(
                        earliest_by_run.items(), key=lambda item: (item[1], item[0])
                    )
                ]
            else:
                target_run_ids = list(run_ids)

            records: list[dict[str, Any]] = []
            for rid in target_run_ids:
                replayed = self.replay_run(rid)
                records.append(
                    {
                        "run_id": replayed["run_id"],
                        "as_of_valid": replayed["as_of_valid"],
                        "as_of_tx": replayed["as_of_tx"],
                        "ontology_snapshot": replayed["ontology_snapshot"],
                        "events": replayed["events"],
                        "proposals": replayed["proposals"],
                    }
                )

        with path.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, sort_keys=True) + "\n")

        return len(records)
