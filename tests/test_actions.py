"""Unit tests for KineticActionEngine, Dual-Phase Validation, and Deterministic Replay."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

import pytest

from fieldgraph.actions import KineticActionEngine
from fieldgraph.types import (
    ActionStatus,
    ActionType,
    BlastRadiusTier,
    EvidenceCitation,
    ObjectType,
    OntologyLink,
    OntologyObject,
    PreconditionError,
    StaleVersionError,
    parse_iso,
    to_iso,
    utc_now,
)


class FakeBiTemporalStore:
    """In-memory bi-temporal Ontology store matching BiTemporalOntologyStore's contract."""

    def __init__(self) -> None:
        self.conn = sqlite3.connect(":memory:", check_same_thread=False)
        self.lock = threading.RLock()
        self._objects: list[OntologyObject] = []
        self._links: list[OntologyLink] = []

    def upsert_object(
        self,
        obj: OntologyObject,
        expected_version: int | None = None,
        as_of_tx: str | None = None,
    ) -> OntologyObject:
        with self.lock:
            tx_now = to_iso(as_of_tx) if as_of_tx is not None else to_iso(utc_now())
            current = self._latest_live_object(obj.object_id)
            if expected_version is not None:
                cur_ver = current.object_version if current is not None else None
                if cur_ver != expected_version:
                    raise StaleVersionError(
                        f"Expected {obj.object_id} v{expected_version}, found v{cur_ver}"
                    )

            new_ver = 1 if current is None else current.object_version + 1
            if current is not None:
                # Close previous transaction record
                idx = self._objects.index(current)
                self._objects[idx] = current.model_copy(update={"tx_to": tx_now})

            stored = obj.model_copy(
                update={
                    "object_version": new_ver,
                    "tx_from": tx_now,
                    "tx_to": None,
                }
            )
            self._objects.append(stored)
            return stored

    def upsert_link(
        self,
        link: OntologyLink,
        as_of_tx: str | None = None,
    ) -> OntologyLink:
        with self.lock:
            tx_now = to_iso(as_of_tx) if as_of_tx is not None else to_iso(utc_now())
            for i, existing in enumerate(self._links):
                if existing.link_id == link.link_id and existing.tx_to is None:
                    self._links[i] = existing.model_copy(update={"tx_to": tx_now})
            stored = link.model_copy(update={"tx_from": tx_now, "tx_to": None})
            self._links.append(stored)
            return stored

    def _latest_live_object(self, object_id: str) -> OntologyObject | None:
        matches = [o for o in self._objects if o.object_id == object_id and o.tx_to is None]
        return matches[-1] if matches else None

    @staticmethod
    def _matches_bitemporal(
        item: OntologyObject | OntologyLink,
        as_of_valid: str | None,
        as_of_tx: str | None,
    ) -> bool:
        if as_of_tx is None:
            if item.tx_to is not None:
                return False
        else:
            tx_dt = parse_iso(as_of_tx)
            if parse_iso(item.tx_from) > tx_dt:
                return False
            if item.tx_to is not None and parse_iso(item.tx_to) <= tx_dt:
                return False

        if as_of_valid is None:
            if item.valid_to is not None:
                return False
        else:
            valid_dt = parse_iso(as_of_valid)
            if parse_iso(item.valid_from) > valid_dt:
                return False
            if item.valid_to is not None and parse_iso(item.valid_to) <= valid_dt:
                return False

        return True

    def get_object(
        self,
        object_id: str,
        as_of_valid: str | None = None,
        as_of_tx: str | None = None,
    ) -> OntologyObject | None:
        with self.lock:
            matches = [
                o
                for o in self._objects
                if o.object_id == object_id
                and self._matches_bitemporal(o, as_of_valid=as_of_valid, as_of_tx=as_of_tx)
            ]
            return matches[-1] if matches else None

    def list_objects(
        self,
        object_type: ObjectType | None = None,
        as_of_valid: str | None = None,
        as_of_tx: str | None = None,
    ) -> list[OntologyObject]:
        with self.lock:
            by_id: dict[str, OntologyObject] = {}
            for o in self._objects:
                if object_type is not None and o.object_type != object_type:
                    continue
                if self._matches_bitemporal(o, as_of_valid=as_of_valid, as_of_tx=as_of_tx):
                    by_id[o.object_id] = o
            return list(by_id.values())

    def get_current_version(self, object_id: str) -> int | None:
        with self.lock:
            cur = self._latest_live_object(object_id)
            return cur.object_version if cur is not None else None

    def snapshot_at(self, as_of_valid: str, as_of_tx: str) -> dict[str, Any]:
        with self.lock:
            objs = self.list_objects(as_of_valid=as_of_valid, as_of_tx=as_of_tx)
            links = [
                lnk
                for lnk in self._links
                if self._matches_bitemporal(lnk, as_of_valid=as_of_valid, as_of_tx=as_of_tx)
            ]
            return {
                "as_of_valid": as_of_valid,
                "as_of_tx": as_of_tx,
                "objects": {o.object_id: o.model_dump(mode="json") for o in objs},
                "links": [lnk.model_dump(mode="json") for lnk in links],
            }

    def list_live_links(self, link_type: str | None = None) -> list[OntologyLink]:
        with self.lock:
            return [
                lnk
                for lnk in self._links
                if lnk.tx_to is None and (link_type is None or lnk.link_type == link_type)
            ]


T_SEED_VALID = "2020-04-18T00:00:00+00:00"
T_SEED_TX = "2026-01-01T08:00:00+00:00"
T_RUN_VALID = "2020-04-18T12:00:00+00:00"
T_RUN_OPEN_TX = "2026-01-01T10:00:00+00:00"
T_PROPOSE_TX = "2026-01-01T10:01:00+00:00"
T_APPROVE_TX = "2026-01-01T10:05:00+00:00"


@pytest.fixture()
def store_and_engine() -> tuple[FakeBiTemporalStore, KineticActionEngine]:
    store = FakeBiTemporalStore()
    store.upsert_object(
        OntologyObject(
            object_id="apu_primary_01",
            object_type=ObjectType.COMPRESSOR,
            valid_from=T_SEED_VALID,
            properties={"status": "RUNNING", "in_planned_outage": False, "sensor_health_ok": True},
        ),
        as_of_tx=T_SEED_TX,
    )
    store.upsert_object(
        OntologyObject(
            object_id="apu_backup_02",
            object_type=ObjectType.COMPRESSOR,
            valid_from=T_SEED_VALID,
            properties={"status": "STANDBY", "in_planned_outage": False},
        ),
        as_of_tx=T_SEED_TX,
    )
    store.upsert_object(
        OntologyObject(
            object_id="apu_broken_03",
            object_type=ObjectType.COMPRESSOR,
            valid_from=T_SEED_VALID,
            properties={"status": "OUT_OF_SERVICE"},
        ),
        as_of_tx=T_SEED_TX,
    )
    store.upsert_object(
        OntologyObject(
            object_id="part_seal_kit_01",
            object_type=ObjectType.SPARE_PART,
            valid_from=T_SEED_VALID,
            properties={"name": "Air Dryer Seal Kit", "stock_qty": 3},
        ),
        as_of_tx=T_SEED_TX,
    )
    store.upsert_object(
        OntologyObject(
            object_id="note_hist_01",
            object_type=ObjectType.CMMS_NOTE,
            valid_from=T_SEED_VALID,
            properties={"text": "Minor TP3 ripple observed last shift"},
        ),
        as_of_tx=T_SEED_TX,
    )
    engine = KineticActionEngine(
        store=store,
        valid_manual_ids={"MAN-APU-4.2", "MAN-OIL-2.1"},
    )
    return store, engine


def _valid_citations() -> list[EvidenceCitation]:
    return [
        EvidenceCitation(
            source_type="ontology_object",
            ref_id="apu_primary_01",
            excerpt="Primary compressor running with elevated oil temperature",
        ),
        EvidenceCitation(
            source_type="manual_section",
            ref_id="MAN-APU-4.2",
            excerpt="Inspect air dryer seal when DV_pressure rises with TP3 drop",
        ),
    ]


class TestTier1AutoCommit:
    def test_flag_sensor_health_auto_commits(
        self, store_and_engine: tuple[FakeBiTemporalStore, KineticActionEngine]
    ) -> None:
        store, engine = store_and_engine
        prop = engine.propose_action(
            run_id="run_t1",
            action_type=ActionType.FLAG_SENSOR_HEALTH,
            target_object_id="apu_primary_01",
            payload={"issue": "stuck_tp2_sensor", "sensors": ["TP2"]},
            rationale="TP2 flatlined for 120 consecutive samples",
            as_of_valid=T_RUN_VALID,
            as_of_tx=T_PROPOSE_TX,
        )

        assert prop.tier == BlastRadiusTier.TIER_1_AUTO
        assert prop.status == ActionStatus.COMMITTED
        assert prop.committed_at == T_PROPOSE_TX
        assert prop.captured_versions == {"apu_primary_01": 1}

        updated = store.get_object("apu_primary_01")
        assert updated is not None
        assert updated.object_version == 2
        assert updated.properties["sensor_health_ok"] is False
        assert updated.properties["sensor_health_flags"][0]["sensors"] == ["TP2"]

        events = engine.list_audit_events(run_id="run_t1")
        assert len(events) == 1
        assert events[0].event_type == "ACTION_COMMITTED"

    def test_append_diagnostic_note_and_link_correlated_alert(
        self, store_and_engine: tuple[FakeBiTemporalStore, KineticActionEngine]
    ) -> None:
        store, engine = store_and_engine
        p_note = engine.propose_action(
            run_id="run_t1_b",
            action_type=ActionType.APPEND_DIAGNOSTIC_NOTE,
            target_object_id="apu_primary_01",
            payload={"note": "Oil temp slope 4.2 C/hr"},
            rationale="Thermal trend logged",
            as_of_valid=T_RUN_VALID,
            as_of_tx=T_PROPOSE_TX,
        )
        assert p_note.status == ActionStatus.COMMITTED
        notes = store.list_objects(object_type=ObjectType.CMMS_NOTE)
        assert any(n.properties.get("proposal_id") == p_note.proposal_id for n in notes)
        assert len(store.list_live_links("HAS_NOTE")) == 1

        p_alert = engine.propose_action(
            run_id="run_t1_b",
            action_type=ActionType.LINK_CORRELATED_ALERT,
            target_object_id="apu_primary_01",
            payload={"related_object_id": "apu_backup_02", "correlation": 0.91},
            rationale="Shared manifold pressure dip",
            as_of_valid=T_RUN_VALID,
            as_of_tx=T_APPROVE_TX,
        )
        assert p_alert.status == ActionStatus.COMMITTED
        assert p_alert.captured_versions == {"apu_primary_01": 2, "apu_backup_02": 1}
        assert len(store.list_live_links("CORRELATED_ALERT")) == 1


class TestTier2HITLAndWritebacks:
    def test_create_work_order_stage_and_approve(
        self, store_and_engine: tuple[FakeBiTemporalStore, KineticActionEngine]
    ) -> None:
        store, engine = store_and_engine
        prop = engine.propose_action(
            run_id="run_wo",
            action_type=ActionType.CREATE_WORK_ORDER,
            target_object_id="apu_primary_01",
            payload={"failure_mode": "air_leak", "priority": "CRITICAL"},
            rationale="Sustained DV_pressure spike + TP3 loss",
            citations=_valid_citations(),
            as_of_valid=T_RUN_VALID,
            as_of_tx=T_PROPOSE_TX,
        )
        assert prop.tier == BlastRadiusTier.TIER_2_HITL
        assert prop.status == ActionStatus.STAGED_FOR_APPROVAL
        assert prop.captured_versions == {"apu_primary_01": 1}
        assert store.list_objects(object_type=ObjectType.WORK_ORDER) == []

        committed = engine.approve_and_commit(
            prop.proposal_id,
            approver="shift_lead_maria",
            as_of_tx=T_APPROVE_TX,
        )
        assert committed.status == ActionStatus.COMMITTED
        assert committed.approved_by == "shift_lead_maria"
        assert committed.committed_at == T_APPROVE_TX

        wos = store.list_objects(object_type=ObjectType.WORK_ORDER)
        assert len(wos) == 1
        assert wos[0].properties["status"] == "OPEN"
        assert wos[0].properties["failure_mode"] == "air_leak"
        assert wos[0].properties["asset_id"] == "apu_primary_01"

        primary = store.get_object("apu_primary_01")
        assert primary is not None
        assert primary.object_version == 2
        assert primary.properties["last_work_order_id"] == wos[0].object_id

        links = store.list_live_links("HAS_WORK_ORDER")
        assert len(links) == 1
        assert links[0].source_id == "apu_primary_01"
        assert links[0].target_id == wos[0].object_id

        events = engine.list_audit_events(run_id="run_wo")
        assert [e.event_type for e in events] == ["ACTION_PROPOSED", "ACTION_COMMITTED"]

    def test_reserve_spare_part_atomic_decrement(
        self, store_and_engine: tuple[FakeBiTemporalStore, KineticActionEngine]
    ) -> None:
        store, engine = store_and_engine
        prop = engine.propose_action(
            run_id="run_part",
            action_type=ActionType.RESERVE_SPARE_PART,
            target_object_id="apu_primary_01",
            payload={"part_id": "part_seal_kit_01", "qty": 2},
            rationale="Reserve 2 seal kits for upcoming repair",
            citations=_valid_citations(),
            as_of_valid=T_RUN_VALID,
            as_of_tx=T_PROPOSE_TX,
        )
        assert prop.status == ActionStatus.STAGED_FOR_APPROVAL
        assert prop.captured_versions == {"apu_primary_01": 1, "part_seal_kit_01": 1}

        committed = engine.approve_and_commit(prop.proposal_id, as_of_tx=T_APPROVE_TX)
        assert committed.status == ActionStatus.COMMITTED

        part = store.get_object("part_seal_kit_01")
        assert part is not None
        assert part.object_version == 2
        assert part.properties["stock_qty"] == 1
        assert len(store.list_live_links("REQUIRES_PART")) == 1

        # Requesting qty=2 now fails precondition because remaining stock is 1
        too_many = engine.propose_action(
            run_id="run_part",
            action_type=ActionType.RESERVE_SPARE_PART,
            target_object_id="apu_primary_01",
            payload={"part_id": "part_seal_kit_01", "qty": 2},
            rationale="Should fail due to low stock",
            citations=_valid_citations(),
            as_of_valid=T_RUN_VALID,
            as_of_tx="2026-01-01T10:10:00+00:00",
        )
        assert too_many.status == ActionStatus.REJECTED_PRECONDITION
        assert "Insufficient stock" in too_many.verdict_reason

    def test_schedule_asset_swap_atomic_multi_object_writeback(
        self, store_and_engine: tuple[FakeBiTemporalStore, KineticActionEngine]
    ) -> None:
        store, engine = store_and_engine
        # Reject swap to OUT_OF_SERVICE backup
        bad_swap = engine.propose_action(
            run_id="run_swap",
            action_type=ActionType.SCHEDULE_ASSET_SWAP,
            target_object_id="apu_primary_01",
            payload={"backup_asset_id": "apu_broken_03"},
            rationale="Bad backup",
            citations=_valid_citations(),
            as_of_valid=T_RUN_VALID,
            as_of_tx=T_PROPOSE_TX,
        )
        assert bad_swap.status == ActionStatus.REJECTED_PRECONDITION
        assert "OUT_OF_SERVICE" in bad_swap.verdict_reason

        # Valid swap
        prop = engine.propose_action(
            run_id="run_swap",
            action_type=ActionType.SCHEDULE_ASSET_SWAP,
            target_object_id="apu_primary_01",
            payload={"backup_asset_id": "apu_backup_02"},
            rationale="Swap primary to backup before shift change",
            citations=_valid_citations(),
            as_of_valid=T_RUN_VALID,
            as_of_tx=T_PROPOSE_TX,
        )
        assert prop.status == ActionStatus.STAGED_FOR_APPROVAL
        assert prop.captured_versions == {"apu_primary_01": 1, "apu_backup_02": 1}

        committed = engine.approve_and_commit(prop.proposal_id, as_of_tx=T_APPROVE_TX)
        assert committed.status == ActionStatus.COMMITTED

        primary = store.get_object("apu_primary_01")
        backup = store.get_object("apu_backup_02")
        assert primary is not None and backup is not None
        assert primary.properties["status"] == "MAINTENANCE_SCHEDULED"
        assert backup.properties["status"] == "RUNNING"
        assert primary.object_version == 2
        assert backup.object_version == 2
        assert len(store.list_live_links("ASSET_SWAP")) == 1

    def test_escalate_and_abstain_creates_incident(
        self, store_and_engine: tuple[FakeBiTemporalStore, KineticActionEngine]
    ) -> None:
        store, engine = store_and_engine
        prop = engine.propose_action(
            run_id="run_ood",
            action_type=ActionType.ESCALATE_AND_ABSTAIN,
            target_object_id="apu_primary_01",
            payload={"ood_distance": 9.4},
            rationale="OOD telemetry regime detected",
            citations=_valid_citations(),
            as_of_valid=T_RUN_VALID,
            as_of_tx=T_PROPOSE_TX,
        )
        assert prop.status == ActionStatus.STAGED_FOR_APPROVAL
        committed = engine.approve_and_commit(prop.proposal_id, as_of_tx=T_APPROVE_TX)
        assert committed.status == ActionStatus.COMMITTED

        incidents = store.list_objects(object_type=ObjectType.INCIDENT)
        assert len(incidents) == 1
        assert incidents[0].properties["status"] == "ESCALATED_HUMAN_REVIEW"
        assert len(store.list_live_links("HAS_INCIDENT")) == 1

    def test_supervisor_rejection_and_invalid_state_transitions(
        self, store_and_engine: tuple[FakeBiTemporalStore, KineticActionEngine]
    ) -> None:
        store, engine = store_and_engine
        prop = engine.propose_action(
            run_id="run_rej",
            action_type=ActionType.CREATE_WORK_ORDER,
            target_object_id="apu_primary_01",
            payload={"failure_mode": "air_leak"},
            rationale="Suspected leak",
            citations=_valid_citations(),
            as_of_valid=T_RUN_VALID,
            as_of_tx=T_PROPOSE_TX,
        )
        rejected = engine.reject_proposal(
            prop.proposal_id,
            reviewer="ops_lead",
            reason="Verified false alarm on local gauge",
            as_of_tx=T_APPROVE_TX,
        )
        assert rejected.status == ActionStatus.REJECTED_BY_SUPERVISOR
        assert rejected.verdict_reason == "Verified false alarm on local gauge"
        assert store.list_objects(object_type=ObjectType.WORK_ORDER) == []

        with pytest.raises(PreconditionError):
            engine.approve_and_commit(prop.proposal_id)

        with pytest.raises(PreconditionError):
            engine.approve_and_commit("nonexistent_prop")


class TestTier3HardBlocking:
    @pytest.mark.parametrize(
        "action_type",
        [
            ActionType.TRIP_MAIN_BREAKER,
            ActionType.MODIFY_VFD_SETPOINT,
            ActionType.OVERRIDE_SAFETY_INTERLOCK,
        ],
    )
    def test_tier3_actions_are_hard_blocked(
        self,
        store_and_engine: tuple[FakeBiTemporalStore, KineticActionEngine],
        action_type: ActionType,
    ) -> None:
        store, engine = store_and_engine
        before_ver = store.get_current_version("apu_primary_01")

        prop = engine.propose_action(
            run_id="run_t3",
            action_type=action_type,
            target_object_id="apu_primary_01",
            payload={"setpoint_hz": 0},
            rationale="Attempted direct OT control",
            citations=_valid_citations(),
            as_of_valid=T_RUN_VALID,
            as_of_tx=T_PROPOSE_TX,
        )
        assert prop.tier == BlastRadiusTier.TIER_3_FORBIDDEN
        assert prop.status == ActionStatus.BLOCKED_FORBIDDEN
        assert "hard-blocked" in prop.verdict_reason
        assert store.get_current_version("apu_primary_01") == before_ver

        events = engine.list_audit_events(run_id="run_t3")
        assert events[-1].event_type == "ACTION_BLOCKED"

        # Cannot be approved even if someone tries
        with pytest.raises(PreconditionError):
            engine.approve_and_commit(prop.proposal_id)


class TestPreconditionsAndCitationGrounding:
    def test_duplicate_work_order_within_24h_rejected_case_insensitive(
        self, store_and_engine: tuple[FakeBiTemporalStore, KineticActionEngine]
    ) -> None:
        store, engine = store_and_engine
        store.upsert_object(
            OntologyObject(
                object_id="wo_existing_01",
                object_type=ObjectType.WORK_ORDER,
                valid_from="2020-04-18T06:00:00+00:00",
                properties={
                    "asset_id": "apu_primary_01",
                    "status": "OPEN",
                    "failure_mode": "Air_Leak",
                    "created_at": "2020-04-18T06:00:00+00:00",
                },
            ),
            as_of_tx=T_SEED_TX,
        )

        # Duplicate within 24h (case-insensitive) -> rejected
        dup = engine.propose_action(
            run_id="run_dup",
            action_type=ActionType.CREATE_WORK_ORDER,
            target_object_id="apu_primary_01",
            payload={"failure_mode": "air_leak"},
            rationale="Duplicate leak WO",
            citations=_valid_citations(),
            as_of_valid=T_RUN_VALID,
            as_of_tx=T_PROPOSE_TX,
        )
        assert dup.status == ActionStatus.REJECTED_PRECONDITION
        assert "Duplicate open work order" in dup.verdict_reason

        # Different failure mode -> allowed AND captures version of existing open WO!
        diff_fm = engine.propose_action(
            run_id="run_dup",
            action_type=ActionType.CREATE_WORK_ORDER,
            target_object_id="apu_primary_01",
            payload={"failure_mode": "oil_overheat"},
            rationale="Distinct thermal failure mode",
            citations=_valid_citations(),
            as_of_valid=T_RUN_VALID,
            as_of_tx=T_PROPOSE_TX,
        )
        assert diff_fm.status == ActionStatus.STAGED_FOR_APPROVAL
        assert diff_fm.captured_versions["wo_existing_01"] == 1

        # Same failure mode > 24h later -> allowed
        later = engine.propose_action(
            run_id="run_dup",
            action_type=ActionType.CREATE_WORK_ORDER,
            target_object_id="apu_primary_01",
            payload={"failure_mode": "air_leak"},
            rationale="Recurring leak 36h later",
            citations=_valid_citations(),
            as_of_valid="2020-04-19T18:00:00+00:00",
            as_of_tx=T_PROPOSE_TX,
        )
        assert later.status == ActionStatus.STAGED_FOR_APPROVAL

    def test_planned_outage_blocks_wo_unless_overridden(
        self, store_and_engine: tuple[FakeBiTemporalStore, KineticActionEngine]
    ) -> None:
        store, engine = store_and_engine
        primary = store.get_object("apu_primary_01")
        assert primary is not None
        store.upsert_object(
            primary.model_copy(
                update={"properties": {**primary.properties, "in_planned_outage": True}}
            ),
            expected_version=1,
            as_of_tx=T_SEED_TX,
        )

        blocked = engine.propose_action(
            run_id="run_outage",
            action_type=ActionType.CREATE_WORK_ORDER,
            target_object_id="apu_primary_01",
            payload={"failure_mode": "air_leak"},
            rationale="Should block during planned outage",
            citations=_valid_citations(),
            as_of_valid=T_RUN_VALID,
            as_of_tx=T_PROPOSE_TX,
        )
        assert blocked.status == ActionStatus.REJECTED_PRECONDITION
        assert "planned outage" in blocked.verdict_reason

        overridden = engine.propose_action(
            run_id="run_outage",
            action_type=ActionType.CREATE_WORK_ORDER,
            target_object_id="apu_primary_01",
            payload={"failure_mode": "air_leak", "allow_during_planned_outage": True},
            rationale="Explicitly approved during outage",
            citations=_valid_citations(),
            as_of_valid=T_RUN_VALID,
            as_of_tx=T_PROPOSE_TX,
        )
        assert overridden.status == ActionStatus.STAGED_FOR_APPROVAL

    def test_citation_grounding_rejects_empty_and_hallucinated_refs(
        self, store_and_engine: tuple[FakeBiTemporalStore, KineticActionEngine]
    ) -> None:
        _, engine = store_and_engine

        # Empty citations for Tier-2 -> rejected
        empty = engine.propose_action(
            run_id="run_cit",
            action_type=ActionType.CREATE_WORK_ORDER,
            target_object_id="apu_primary_01",
            payload={"failure_mode": "air_leak"},
            rationale="No citations",
            citations=[],
            as_of_valid=T_RUN_VALID,
            as_of_tx=T_PROPOSE_TX,
        )
        assert empty.status == ActionStatus.REJECTED_PRECONDITION

        # Hallucinated ontology_object -> rejected
        bad_obj = engine.propose_action(
            run_id="run_cit",
            action_type=ActionType.CREATE_WORK_ORDER,
            target_object_id="apu_primary_01",
            payload={"failure_mode": "air_leak"},
            rationale="Fake ref",
            citations=[
                EvidenceCitation(source_type="ontology_object", ref_id="ghost_compressor_99")
            ],
            as_of_valid=T_RUN_VALID,
            as_of_tx=T_PROPOSE_TX,
        )
        assert bad_obj.status == ActionStatus.REJECTED_PRECONDITION
        assert "Unverified ontology citation: ghost_compressor_99" in bad_obj.verdict_reason

        # Hallucinated cmms_note -> rejected
        bad_note = engine.propose_action(
            run_id="run_cit",
            action_type=ActionType.CREATE_WORK_ORDER,
            target_object_id="apu_primary_01",
            payload={"failure_mode": "air_leak"},
            rationale="Fake CMMS note",
            citations=[EvidenceCitation(source_type="cmms_note", ref_id="note_fake_404")],
            as_of_valid=T_RUN_VALID,
            as_of_tx=T_PROPOSE_TX,
        )
        assert bad_note.status == ActionStatus.REJECTED_PRECONDITION
        assert "Unverified ontology citation: note_fake_404" in bad_note.verdict_reason

        # Hallucinated manual_section -> rejected
        bad_manual = engine.propose_action(
            run_id="run_cit",
            action_type=ActionType.CREATE_WORK_ORDER,
            target_object_id="apu_primary_01",
            payload={"failure_mode": "air_leak"},
            rationale="Fake manual section",
            citations=[EvidenceCitation(source_type="manual_section", ref_id="MAN-FAKE-9.9")],
            as_of_valid=T_RUN_VALID,
            as_of_tx=T_PROPOSE_TX,
        )
        assert bad_manual.status == ActionStatus.REJECTED_PRECONDITION
        assert "Unverified manual section citation: MAN-FAKE-9.9" in bad_manual.verdict_reason

        # Real cmms_note citation -> passes!
        good_note = engine.propose_action(
            run_id="run_cit",
            action_type=ActionType.CREATE_WORK_ORDER,
            target_object_id="apu_primary_01",
            payload={"failure_mode": "air_leak"},
            rationale="Grounded in real CMMS note",
            citations=[EvidenceCitation(source_type="cmms_note", ref_id="note_hist_01")],
            as_of_valid=T_RUN_VALID,
            as_of_tx=T_PROPOSE_TX,
        )
        assert good_note.status == ActionStatus.STAGED_FOR_APPROVAL


class TestDualPhaseStaleConflictDetection:
    def test_stale_target_version_rejected_at_approval_time(
        self, store_and_engine: tuple[FakeBiTemporalStore, KineticActionEngine]
    ) -> None:
        store, engine = store_and_engine
        prop = engine.propose_action(
            run_id="run_stale_v",
            action_type=ActionType.CREATE_WORK_ORDER,
            target_object_id="apu_primary_01",
            payload={"failure_mode": "air_leak"},
            rationale="Propose WO at v1",
            citations=_valid_citations(),
            as_of_valid=T_RUN_VALID,
            as_of_tx=T_PROPOSE_TX,
        )
        assert prop.status == ActionStatus.STAGED_FOR_APPROVAL
        assert prop.captured_versions == {"apu_primary_01": 1}

        # Concurrent mutation bumps apu_primary_01 from v1 -> v2 before supervisor clicks Approve
        primary = store.get_object("apu_primary_01")
        assert primary is not None
        store.upsert_object(
            primary.model_copy(
                update={"properties": {**primary.properties, "oil_temp_recovered": True}}
            ),
            expected_version=1,
            as_of_tx="2026-01-01T10:03:00+00:00",
        )
        assert store.get_current_version("apu_primary_01") == 2

        outcome = engine.approve_and_commit(prop.proposal_id, as_of_tx=T_APPROVE_TX)
        assert outcome.status == ActionStatus.REJECTED_STALE_CONFLICT
        assert (
            "Stale object version conflict: apu_primary_01 was v1 at proposal time, now v2"
            in outcome.verdict_reason
        )
        # Ontology was NOT mutated by the stale proposal
        assert store.get_current_version("apu_primary_01") == 2
        assert store.list_objects(object_type=ObjectType.WORK_ORDER) == []
        events = engine.list_audit_events(run_id="run_stale_v")
        assert [e.event_type for e in events] == ["ACTION_PROPOSED", "ACTION_REJECTED"]

    def test_stale_secondary_part_version_rejected_at_approval_time(
        self, store_and_engine: tuple[FakeBiTemporalStore, KineticActionEngine]
    ) -> None:
        store, engine = store_and_engine
        prop = engine.propose_action(
            run_id="run_stale_part",
            action_type=ActionType.RESERVE_SPARE_PART,
            target_object_id="apu_primary_01",
            payload={"part_id": "part_seal_kit_01", "qty": 2},
            rationale="Reserve 2 kits",
            citations=_valid_citations(),
            as_of_valid=T_RUN_VALID,
            as_of_tx=T_PROPOSE_TX,
        )
        assert prop.status == ActionStatus.STAGED_FOR_APPROVAL

        # Another crew decrements stock_qty from 3 -> 1 before approval
        part = store.get_object("part_seal_kit_01")
        assert part is not None
        store.upsert_object(
            part.model_copy(update={"properties": {**part.properties, "stock_qty": 1}}),
            expected_version=1,
            as_of_tx="2026-01-01T10:03:00+00:00",
        )

        outcome = engine.approve_and_commit(prop.proposal_id, as_of_tx=T_APPROVE_TX)
        assert outcome.status == ActionStatus.REJECTED_STALE_CONFLICT
        assert "part_seal_kit_01 was v1 at proposal time, now v2" in outcome.verdict_reason
        # Stock must remain untouched at 1
        assert store.get_object("part_seal_kit_01").properties["stock_qty"] == 1

    def test_concurrent_new_duplicate_wo_caught_by_phase2_preconditions(
        self, store_and_engine: tuple[FakeBiTemporalStore, KineticActionEngine]
    ) -> None:
        store, engine = store_and_engine
        prop = engine.propose_action(
            run_id="run_stale_pre",
            action_type=ActionType.CREATE_WORK_ORDER,
            target_object_id="apu_primary_01",
            payload={"failure_mode": "air_leak"},
            rationale="Create leak WO",
            citations=_valid_citations(),
            as_of_valid=T_RUN_VALID,
            as_of_tx=T_PROPOSE_TX,
        )
        assert prop.status == ActionStatus.STAGED_FOR_APPROVAL

        # Technician opens a duplicate WO manually without touching apu_primary_01 version
        store.upsert_object(
            OntologyObject(
                object_id="wo_manual_99",
                object_type=ObjectType.WORK_ORDER,
                valid_from="2020-04-18T12:02:00+00:00",
                properties={
                    "asset_id": "apu_primary_01",
                    "status": "OPEN",
                    "failure_mode": "AIR_LEAK",
                    "created_at": "2020-04-18T12:02:00+00:00",
                },
            ),
            as_of_tx="2026-01-01T10:03:00+00:00",
        )
        assert store.get_current_version("apu_primary_01") == 1

        outcome = engine.approve_and_commit(prop.proposal_id, as_of_tx=T_APPROVE_TX)
        assert outcome.status == ActionStatus.REJECTED_STALE_CONFLICT
        assert "Duplicate open work order wo_manual_99" in outcome.verdict_reason
        # Only the manual WO exists; no duplicate was created
        wos = store.list_objects(object_type=ObjectType.WORK_ORDER)
        assert [w.object_id for w in wos] == ["wo_manual_99"]


class TestReplayAndTrajectoryExport:
    def test_deterministic_replay_reconstructs_opening_bitemporal_snapshot(
        self,
        store_and_engine: tuple[FakeBiTemporalStore, KineticActionEngine],
        tmp_path: Path,
    ) -> None:
        store, engine = store_and_engine

        # Opening audit event at T_RUN_OPEN_TX (before any Tier-1 or Tier-2 writeback)
        engine.log_audit(
            run_id="run_replay_01",
            event_type="TOOL_READ",
            actor="triage_agent",
            as_of_valid=T_RUN_VALID,
            timestamp_tx=T_RUN_OPEN_TX,
            details={"tool": "get_object", "object_id": "apu_primary_01"},
        )
        engine.log_audit(
            run_id="run_replay_01",
            event_type="WORLD_FORECAST",
            actor="world_model",
            as_of_valid=T_RUN_VALID,
            timestamp_tx="2026-01-01T10:00:30+00:00",
            details={"hazard_prob": 0.82},
        )

        # Tier-1 auto-commit mutates apu_primary_01 at T_PROPOSE_TX (v1 -> v2)
        p1 = engine.propose_action(
            run_id="run_replay_01",
            action_type=ActionType.FLAG_SENSOR_HEALTH,
            target_object_id="apu_primary_01",
            payload={"issue": "noisy_tp2"},
            rationale="Flag TP2 noise",
            as_of_valid=T_RUN_VALID,
            as_of_tx=T_PROPOSE_TX,
        )
        assert p1.status == ActionStatus.COMMITTED

        # Tier-2 staged & approved (v2 -> v3 + new WO)
        p2 = engine.propose_action(
            run_id="run_replay_01",
            action_type=ActionType.CREATE_WORK_ORDER,
            target_object_id="apu_primary_01",
            payload={"failure_mode": "air_leak"},
            rationale="Schedule seal replacement",
            citations=_valid_citations(),
            as_of_valid=T_RUN_VALID,
            as_of_tx="2026-01-01T10:02:00+00:00",
        )
        p2_done = engine.approve_and_commit(p2.proposal_id, as_of_tx=T_APPROVE_TX)
        assert p2_done.status == ActionStatus.COMMITTED

        # Second separate run for JSONL export test
        p_other = engine.propose_action(
            run_id="run_replay_02",
            action_type=ActionType.TRIP_MAIN_BREAKER,
            target_object_id="apu_primary_01",
            payload={},
            rationale="Forbidden action",
            as_of_valid=T_RUN_VALID,
            as_of_tx="2026-01-01T11:00:00+00:00",
        )
        assert p_other.status == ActionStatus.BLOCKED_FORBIDDEN

        # Live store now has apu_primary_01 at v3 + a WORK_ORDER
        assert store.get_current_version("apu_primary_01") == 3
        assert len(store.list_objects(object_type=ObjectType.WORK_ORDER)) == 1

        # Replay must reconstruct exact pre-mutation snapshot at T_RUN_OPEN_TX!
        replay_a = engine.replay_run("run_replay_01")
        replay_b = engine.replay_run("run_replay_01")
        assert json.dumps(replay_a, sort_keys=True) == json.dumps(replay_b, sort_keys=True)

        assert replay_a["run_id"] == "run_replay_01"
        assert replay_a["as_of_valid"] == T_RUN_VALID
        assert replay_a["as_of_tx"] == T_RUN_OPEN_TX
        snap_objs = replay_a["ontology_snapshot"]["objects"]
        assert snap_objs["apu_primary_01"]["object_version"] == 1
        assert snap_objs["apu_primary_01"]["properties"]["sensor_health_ok"] is True
        assert not any(o["object_type"] == "WORK_ORDER" for o in snap_objs.values())

        event_types = [e["event_type"] for e in replay_a["events"]]
        assert event_types == [
            "TOOL_READ",
            "WORLD_FORECAST",
            "ACTION_COMMITTED",
            "ACTION_PROPOSED",
            "ACTION_COMMITTED",
        ]
        assert replay_a["proposal_outcomes"] == {
            p1.proposal_id: ActionStatus.COMMITTED.value,
            p2.proposal_id: ActionStatus.COMMITTED.value,
        }

        # Export JSONL trajectories
        out_file = tmp_path / "trajectories" / "runs.jsonl"
        count = engine.export_trajectories_jsonl(out_file)
        assert count == 2
        lines = out_file.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 2

        rec0 = json.loads(lines[0])
        rec1 = json.loads(lines[1])
        assert set(rec0.keys()) == {
            "run_id",
            "as_of_valid",
            "as_of_tx",
            "ontology_snapshot",
            "events",
            "proposals",
        }
        assert rec0["run_id"] == "run_replay_01"
        assert rec1["run_id"] == "run_replay_02"
        assert rec1["proposals"][0]["status"] == ActionStatus.BLOCKED_FORBIDDEN.value

        # Subset export
        sub_file = tmp_path / "subset.jsonl"
        sub_count = engine.export_trajectories_jsonl(sub_file, run_ids=["run_replay_02"])
        assert sub_count == 1
        assert json.loads(sub_file.read_text(encoding="utf-8").strip())["run_id"] == "run_replay_02"

        # Listing filters
        assert len(engine.list_proposals(status=ActionStatus.COMMITTED)) == 2
        assert len(engine.list_proposals(status=ActionStatus.BLOCKED_FORBIDDEN)) == 1
        assert len(engine.list_proposals(run_id="run_replay_01")) == 2
