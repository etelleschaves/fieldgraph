"""Unit and Hypothesis property tests for fieldgraph.ontology."""

from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fieldgraph.ontology import BiTemporalOntologyStore, seed_metropt_skid
from fieldgraph.types import (
    ObjectType,
    OntologyLink,
    OntologyObject,
    Provenance,
    StaleVersionError,
)


def _ts(hour: int, minute: int = 0, second: int = 0, day: int = 1) -> str:
    return datetime(2020, 4, day, hour, minute, second, tzinfo=timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Basic store & SQLite configuration tests
# ---------------------------------------------------------------------------


def test_file_backed_store_enables_wal_and_foreign_keys(tmp_path: Path) -> None:
    db_file = tmp_path / "subdir" / "ontology.sqlite"
    with BiTemporalOntologyStore(db_file) as store:
        mode = store.conn.execute("PRAGMA journal_mode").fetchone()[0]
        fk = store.conn.execute("PRAGMA foreign_keys").fetchone()[0]
        assert str(mode).lower() == "wal"
        assert int(fk) == 1
        assert store.lock is not None

        obj = OntologyObject(
            object_id="comp_01",
            object_type=ObjectType.COMPRESSOR,
            valid_from=_ts(0),
            properties={"status": "RUNNING"},
        )
        saved = store.upsert_object(obj, as_of_tx=_ts(0))
        assert saved.object_version == 1

    # Re-open from disk and verify persistence
    with BiTemporalOntologyStore(db_file) as reopened:
        loaded = reopened.get_object("comp_01")
        assert loaded is not None
        assert loaded.properties["status"] == "RUNNING"
        assert reopened.get_current_version("comp_01") == 1


def test_nested_external_transaction_rollback_atomicity() -> None:
    store = BiTemporalOntologyStore(":memory:")
    base = OntologyObject(
        object_id="comp_01",
        object_type=ObjectType.COMPRESSOR,
        valid_from=_ts(0),
        properties={"status": "RUNNING"},
    )
    store.upsert_object(base, as_of_tx=_ts(0))

    # 1. Atomic rollback via store.transaction()
    with pytest.raises(RuntimeError, match="downstream failure"):
        with store.transaction():
            store.upsert_object(
                base.model_copy(
                    update={"valid_from": _ts(1), "properties": {"status": "STANDBY"}}
                ),
                expected_version=1,
                as_of_tx=_ts(1),
            )
            raise RuntimeError("downstream failure")

    current = store.get_object("comp_01")
    assert current is not None
    assert current.object_version == 1
    assert current.properties["status"] == "RUNNING"

    # 2. Atomic rollback inside an external BEGIN transaction on store.conn (e.g. KineticActionEngine)
    with pytest.raises(RuntimeError, match="external failure"):
        with store.lock:
            with store.conn:
                store.conn.execute("BEGIN")
                store.upsert_object(
                    base.model_copy(
                        update={"valid_from": _ts(1), "properties": {"status": "STOPPED"}}
                    ),
                    expected_version=1,
                    as_of_tx=_ts(1),
                )
                raise RuntimeError("external failure")

    current2 = store.get_object("comp_01")
    assert current2 is not None
    assert current2.object_version == 1
    assert current2.properties["status"] == "RUNNING"


# ---------------------------------------------------------------------------
# Bi-temporal upsert, history, and optimistic concurrency
# ---------------------------------------------------------------------------


def test_upsert_preserves_valid_and_tx_history() -> None:
    store = BiTemporalOntologyStore()
    tx0, tx1, tx2 = _ts(0, 0), _ts(1, 0), _ts(2, 0)
    v0, v1, v2 = _ts(0, 0), _ts(1, 0), _ts(2, 0)

    o1 = store.upsert_object(
        OntologyObject(
            object_id="apu_01",
            object_type=ObjectType.COMPRESSOR,
            valid_from=v0,
            properties={"status": "RUNNING", "oil_temp": 62.0},
        ),
        expected_version=0,
        as_of_tx=tx0,
    )
    assert o1.object_version == 1

    o2 = store.upsert_object(
        OntologyObject(
            object_id="apu_01",
            object_type=ObjectType.COMPRESSOR,
            valid_from=v1,
            properties={"status": "DERATED", "oil_temp": 78.0},
        ),
        expected_version=1,
        as_of_tx=tx1,
    )
    assert o2.object_version == 2

    o3 = store.upsert_object(
        OntologyObject(
            object_id="apu_01",
            object_type=ObjectType.COMPRESSOR,
            valid_from=v2,
            properties={"status": "STOPPED", "oil_temp": 84.0},
        ),
        expected_version=2,
        as_of_tx=tx2,
    )
    assert o3.object_version == 3
    assert store.get_current_version("apu_01") == 3

    # Latest belief at different valid times
    assert store.get_object("apu_01", as_of_valid=_ts(0, 30)).properties["status"] == "RUNNING"  # type: ignore[union-attr]
    assert store.get_object("apu_01", as_of_valid=_ts(1, 30)).properties["status"] == "DERATED"  # type: ignore[union-attr]
    assert store.get_object("apu_01", as_of_valid=_ts(2, 30)).properties["status"] == "STOPPED"  # type: ignore[union-attr]

    # Point-in-time replay at tx0: we believed it was STILL RUNNING at v1 and v2
    replay_tx0_at_v2 = store.get_object("apu_01", as_of_valid=_ts(2, 30), as_of_tx=tx0)
    assert replay_tx0_at_v2 is not None
    assert replay_tx0_at_v2.properties["status"] == "RUNNING"
    assert replay_tx0_at_v2.object_version == 1

    # Point-in-time replay at tx1: we believed it was DERATED at v2
    replay_tx1_at_v2 = store.get_object("apu_01", as_of_valid=_ts(2, 30), as_of_tx=tx1)
    assert replay_tx1_at_v2 is not None
    assert replay_tx1_at_v2.properties["status"] == "DERATED"
    assert replay_tx1_at_v2.object_version == 2

    # Half-open boundary: valid_from is inclusive, valid_to is exclusive
    assert store.get_object("apu_01", as_of_valid=v1).properties["status"] == "DERATED"  # type: ignore[union-attr]
    assert store.get_object("apu_01", as_of_valid=_ts(0, 59, 59)).properties["status"] == "RUNNING"  # type: ignore[union-attr]

    # list_objects with as_of_valid=None returns ONE current row per object_id
    listed = store.list_objects(object_type=ObjectType.COMPRESSOR)
    assert len(listed) == 1
    assert listed[0].object_version == 3
    assert listed[0].properties["status"] == "STOPPED"

    # Full history contains closed + open rows ordered by (tx_from, valid_from)
    hist = store.object_history("apu_01")
    assert len(hist) >= 5
    tx_valid_pairs = [(h.tx_from, h.valid_from) for h in hist]
    assert tx_valid_pairs == sorted(tx_valid_pairs)


def test_optimistic_concurrency_raises_stale_version_error() -> None:
    store = BiTemporalOntologyStore()
    obj = OntologyObject(
        object_id="part_01",
        object_type=ObjectType.SPARE_PART,
        valid_from=_ts(0),
        properties={"stock_qty": 2},
    )

    # Non-existent object with expected_version > 0 fails
    with pytest.raises(StaleVersionError):
        store.upsert_object(obj, expected_version=1, as_of_tx=_ts(0))

    # Create succeeds with expected_version=0 or None
    v1 = store.upsert_object(obj, expected_version=0, as_of_tx=_ts(0))
    assert v1.object_version == 1

    # Update with matching version succeeds
    v2 = store.upsert_object(
        obj.model_copy(update={"valid_from": _ts(1), "properties": {"stock_qty": 1}}),
        expected_version=1,
        as_of_tx=_ts(1),
    )
    assert v2.object_version == 2

    # Stale writer still holding version 1 fails
    with pytest.raises(StaleVersionError):
        store.upsert_object(
            obj.model_copy(update={"valid_from": _ts(2), "properties": {"stock_qty": 0}}),
            expected_version=1,
            as_of_tx=_ts(2),
        )

    # Store remains untouched at version 2
    assert store.get_current_version("part_01") == 2
    assert store.get_object("part_01").properties["stock_qty"] == 1  # type: ignore[union-attr]


def test_timestamp_normalization_and_validation() -> None:
    store = BiTemporalOntologyStore()
    # Insert using Z notation and +02:00 offset
    store.upsert_object(
        OntologyObject(
            object_id="s1",
            object_type=ObjectType.SENSOR,
            valid_from="2020-04-01T00:00:00Z",
            properties={"val": 1},
        ),
        as_of_tx="2020-04-01T02:00:00+02:00",  # == 00:00:00Z
    )
    got = store.get_object(
        "s1",
        as_of_valid="2020-04-01T01:00:00+01:00",  # == 00:00:00Z
        as_of_tx="2020-04-01T00:00:00.000000+00:00",
    )
    assert got is not None
    assert got.properties["val"] == 1

    # Invalid interval valid_to <= valid_from
    with pytest.raises(ValueError, match="valid_to"):
        store.upsert_object(
            OntologyObject(
                object_id="s1",
                object_type=ObjectType.SENSOR,
                valid_from=_ts(2),
                valid_to=_ts(1),
                properties={"val": 2},
            ),
            as_of_tx=_ts(1),
        )

    # Backwards transaction time rejected
    with pytest.raises(ValueError, match="Transaction time"):
        store.upsert_object(
            OntologyObject(
                object_id="s1",
                object_type=ObjectType.SENSOR,
                valid_from=_ts(1),
                properties={"val": 3},
            ),
            as_of_tx="2020-03-31T23:00:00+00:00",
        )


# ---------------------------------------------------------------------------
# Late-arriving OT packets & bi-temporal replay
# ---------------------------------------------------------------------------


def test_late_arriving_ot_packet_splits_slice_and_preserves_replay() -> None:
    store = BiTemporalOntologyStore()
    tx_init = _ts(0, 0)
    tx_later = _ts(3, 0)
    tx_late_arrival = _ts(5, 0)

    # T=00:00 -> normal telemetry recorded
    store.upsert_object(
        OntologyObject(
            object_id="apu_primary_01",
            object_type=ObjectType.COMPRESSOR,
            valid_from=_ts(0, 0),
            properties={"status": "RUNNING", "oil_temp": 60.0, "lps_alarm": False},
            provenance=Provenance(source_system="metropt_plc", raw_tag="PLC.APU01"),
        ),
        as_of_tx=tx_init,
    )

    # T=03:00 -> forward update recorded
    store.upsert_object(
        OntologyObject(
            object_id="apu_primary_01",
            object_type=ObjectType.COMPRESSOR,
            valid_from=_ts(3, 0),
            properties={"status": "RUNNING", "oil_temp": 64.0, "lps_alarm": False},
            provenance=Provenance(source_system="metropt_plc", raw_tag="PLC.APU01"),
        ),
        as_of_tx=tx_later,
    )

    # T=05:00 -> late OT packet arrives revealing a 1-hour spike during [01:00, 02:00)
    late_prov = Provenance(
        source_system="metropt_plc_backfill",
        raw_tag="PLC.APU01.BURST",
        record_id="PKT-LATE-991",
        ingested_at=tx_late_arrival,
    )
    patched = store.ingest_late_update(
        object_id="apu_primary_01",
        properties_patch={"oil_temp": 86.5, "lps_alarm": True},
        valid_from=_ts(1, 0),
        valid_to=_ts(2, 0),
        provenance=late_prov,
        as_of_tx=tx_late_arrival,
    )
    assert patched.object_version == 3
    assert patched.properties == {"status": "RUNNING", "oil_temp": 86.5, "lps_alarm": True}
    assert patched.provenance.record_id == "PKT-LATE-991"

    # Query BEFORE late arrival (tx = 04:00): OLD belief preserved!
    tx_before_late = _ts(4, 0)
    before = store.get_object("apu_primary_01", as_of_valid=_ts(1, 30), as_of_tx=tx_before_late)
    assert before is not None
    assert before.properties["oil_temp"] == 60.0
    assert before.properties["lps_alarm"] is False

    # Query AFTER late arrival (tx = 06:00): CORRECTED state returned!
    tx_after_late = _ts(6, 0)
    during_spike = store.get_object("apu_primary_01", as_of_valid=_ts(1, 30), as_of_tx=tx_after_late)
    assert during_spike is not None
    assert during_spike.properties["oil_temp"] == 86.5
    assert during_spike.properties["lps_alarm"] is True

    # Pre-slice [00:00, 01:00) and post-slice [02:00, 03:00) and latest [03:00, None) intact!
    pre = store.get_object("apu_primary_01", as_of_valid=_ts(0, 30), as_of_tx=tx_after_late)
    post = store.get_object("apu_primary_01", as_of_valid=_ts(2, 30), as_of_tx=tx_after_late)
    latest = store.get_object("apu_primary_01", as_of_valid=_ts(4, 0), as_of_tx=tx_after_late)
    assert pre is not None and pre.properties["oil_temp"] == 60.0
    assert post is not None and post.properties["oil_temp"] == 60.0
    assert latest is not None and latest.properties["oil_temp"] == 64.0

    # Subsequent forward upsert gets strictly monotonic version 4
    v4 = store.upsert_object(
        OntologyObject(
            object_id="apu_primary_01",
            object_type=ObjectType.COMPRESSOR,
            valid_from=_ts(6, 0),
            properties={"status": "STANDBY", "oil_temp": 55.0, "lps_alarm": False},
        ),
        expected_version=store.get_current_version("apu_primary_01"),
        as_of_tx=_ts(6, 0),
    )
    assert v4.object_version == 4


def test_late_update_unknown_object_raises_key_error() -> None:
    store = BiTemporalOntologyStore()
    with pytest.raises(KeyError):
        store.ingest_late_update("does_not_exist", {"x": 1}, valid_from=_ts(1))


def test_late_update_spanning_multiple_slices() -> None:
    store = BiTemporalOntologyStore()
    store.upsert_object(
        OntologyObject(
            object_id="a1",
            object_type=ObjectType.SENSOR,
            valid_from=_ts(0),
            properties={"v": 1, "base": "keep"},
        ),
        as_of_tx=_ts(0),
    )
    store.upsert_object(
        OntologyObject(
            object_id="a1",
            object_type=ObjectType.SENSOR,
            valid_from=_ts(2),
            properties={"v": 2, "base": "keep"},
        ),
        as_of_tx=_ts(2),
    )
    # Late patch across [01:00, 03:00) spans both [00:00, 02:00) and [02:00, None)
    store.ingest_late_update(
        "a1",
        {"v": 99},
        valid_from=_ts(1),
        valid_to=_ts(3),
        as_of_tx=_ts(4),
    )
    assert store.get_object("a1", as_of_valid=_ts(0, 30)).properties["v"] == 1  # type: ignore[union-attr]
    assert store.get_object("a1", as_of_valid=_ts(1, 30)).properties["v"] == 99  # type: ignore[union-attr]
    assert store.get_object("a1", as_of_valid=_ts(2, 30)).properties["v"] == 99  # type: ignore[union-attr]
    assert store.get_object("a1", as_of_valid=_ts(3, 30)).properties["v"] == 2  # type: ignore[union-attr]
    # Replay before tx=4 still sees original v=1 at 01:30 and v=2 at 02:30
    assert store.get_object("a1", as_of_valid=_ts(1, 30), as_of_tx=_ts(3)).properties["v"] == 1  # type: ignore[union-attr]
    assert store.get_object("a1", as_of_valid=_ts(2, 30), as_of_tx=_ts(3)).properties["v"] == 2  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# Links, snapshots, and subgraph traversal
# ---------------------------------------------------------------------------


def test_bitemporal_links_and_endpoint_reassignment() -> None:
    store = BiTemporalOntologyStore()
    for oid in ("motor_1", "comp_a", "comp_b"):
        store.upsert_object(
            OntologyObject(object_id=oid, object_type=ObjectType.MOTOR, valid_from=_ts(0)),
            as_of_tx=_ts(0),
        )

    store.upsert_link(
        OntologyLink(
            link_id="lnk_drive",
            link_type="DRIVES",
            source_id="motor_1",
            target_id="comp_a",
            valid_from=_ts(0),
        ),
        as_of_tx=_ts(0),
    )
    # At valid_from=2h, motor_1 is re-coupled to comp_b
    store.upsert_link(
        OntologyLink(
            link_id="lnk_drive",
            link_type="DRIVES",
            source_id="motor_1",
            target_id="comp_b",
            valid_from=_ts(2),
        ),
        as_of_tx=_ts(2),
    )

    # Current (as_of_valid=None): comp_a must NOT appear as current target!
    assert store.list_links(target_id="comp_a") == []
    cur_b = store.list_links(target_id="comp_b")
    assert len(cur_b) == 1 and cur_b[0].link_id == "lnk_drive"

    # Historical valid_time=1h: still linked to comp_a
    past_a = store.list_links(target_id="comp_a", as_of_valid=_ts(1))
    assert len(past_a) == 1 and past_a[0].target_id == "comp_a"

    # Historical tx_time=1h at valid_time=3h: at tx=1h we believed it still drove comp_a
    replay = store.list_links(source_id="motor_1", as_of_valid=_ts(3), as_of_tx=_ts(1))
    assert len(replay) == 1 and replay[0].target_id == "comp_a"


def test_snapshot_at_and_traverse_subgraph() -> None:
    store = BiTemporalOntologyStore()
    ids = seed_metropt_skid(store, as_of_valid=_ts(0), as_of_tx=_ts(0))

    snap = store.snapshot_at(as_of_valid=_ts(1), as_of_tx=_ts(1))
    assert snap["as_of_valid"] == _ts(1)
    assert snap["as_of_tx"] == _ts(1)
    assert len(snap["objects"]) == len(ids)
    assert len(snap["links"]) > 0

    # Depth 0 returns only the root
    sub0 = store.traverse_subgraph("apu_primary_01", depth=0)
    assert [o.object_id for o in sub0["objects"]] == ["apu_primary_01"]
    assert sub0["links"] == []

    # Depth 1 reaches direct neighbors (both incoming and outgoing)
    sub1 = store.traverse_subgraph("apu_primary_01", depth=1)
    d1_ids = {o.object_id for o in sub1["objects"]}
    assert "skid_apu_01" in d1_ids  # incoming CONTAINS
    assert "motor_apu_01" in d1_ids  # incoming DRIVES
    assert "apu_backup_01" in d1_ids  # outgoing REDUNDANT_WITH
    assert "sensor_tp3" in d1_ids  # incoming MONITORS
    assert "part_dryer_valve_kit" in d1_ids  # outgoing REQUIRES_PART
    assert "vfd_apu_01" not in d1_ids  # depth 2 away

    # Depth 3 reaches full operational topology including VFD, shifts, and plant
    sub3 = store.traverse_subgraph("apu_primary_01", depth=3)
    d3_ids = {o.object_id for o in sub3["objects"]}
    assert set(ids.values()).issubset(d3_ids)

    # Unknown root returns empty subgraph
    missing = store.traverse_subgraph("unknown_asset", depth=2)
    assert missing == {"root_id": "unknown_asset", "objects": [], "links": []}


def test_seed_metropt_skid_coherence() -> None:
    store = BiTemporalOntologyStore()
    mapping = seed_metropt_skid(store)

    expected_keys = {
        "plant",
        "line",
        "skid",
        "primary_compressor",
        "backup_compressor",
        "motor",
        "vfd",
        "sensor_tp2",
        "sensor_tp3",
        "sensor_oil_temp",
        "sensor_motor_current",
        "sensor_lps",
        "sensor_oil_level",
        "sensor_dv_pressure",
        "part_dryer_valve_kit",
        "part_oil_seal_kit",
        "part_lps_switch",
        "shift_day",
        "shift_night",
    }
    assert set(mapping.keys()) == expected_keys

    primary = store.get_object("apu_primary_01")
    backup = store.get_object("apu_backup_01")
    motor = store.get_object("motor_apu_01")
    vfd = store.get_object("vfd_apu_01")
    assert primary is not None and primary.object_type == ObjectType.COMPRESSOR
    assert primary.properties["status"] == "RUNNING"
    assert primary.properties["redundancy_group"] == "apu_skid_01"
    assert primary.properties["unplanned_outage_cost_usd"] == 18500.0

    assert backup is not None and backup.properties["status"] == "STANDBY"
    assert backup.properties["redundancy_group"] == "apu_skid_01"

    assert motor is not None and motor.properties["rated_power_kw"] == 15.0
    assert motor.properties["rated_current_a"] == 9.5

    assert vfd is not None and vfd.properties["setpoint_hz"] == 50.0
    assert vfd.properties["interlock_enabled"] is True

    # Every sensor has explicit raw PLC tag provenance
    sensors = store.list_objects(object_type=ObjectType.SENSOR)
    assert len(sensors) == 7
    for s in sensors:
        assert s.provenance.raw_tag is not None and s.provenance.raw_tag.startswith("PLC.APU01.")

    # Spare parts & shifts match exact spec
    assert store.get_object("part_dryer_valve_kit").properties["stock_qty"] == 2  # type: ignore[union-attr]
    assert store.get_object("part_dryer_valve_kit").properties["unit_cost_usd"] == 680.0  # type: ignore[union-attr]
    assert store.get_object("part_oil_seal_kit").properties["stock_qty"] == 1  # type: ignore[union-attr]
    assert store.get_object("part_oil_seal_kit").properties["unit_cost_usd"] == 920.0  # type: ignore[union-attr]
    assert store.get_object("part_lps_switch").properties["stock_qty"] == 3  # type: ignore[union-attr]
    assert store.get_object("part_lps_switch").properties["unit_cost_usd"] == 210.0  # type: ignore[union-attr]
    assert store.get_object("shift_day").properties["crew_available"] == 2  # type: ignore[union-attr]
    assert store.get_object("shift_night").properties["crew_available"] == 1  # type: ignore[union-attr]


def test_thread_safety_concurrent_reads_and_writes() -> None:
    store = BiTemporalOntologyStore()
    seed_metropt_skid(store, as_of_valid=_ts(0), as_of_tx=_ts(0))
    errors: list[Exception] = []

    def writer(worker_idx: int) -> None:
        try:
            for step in range(10):
                store.upsert_object(
                    OntologyObject(
                        object_id=f"worker_obj_{worker_idx}",
                        object_type=ObjectType.CMMS_NOTE,
                        valid_from=(
                            datetime(2020, 4, 2, tzinfo=timezone.utc) + timedelta(minutes=step)
                        ).isoformat(),
                        properties={"step": step},
                    )
                )
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    def reader() -> None:
        try:
            for _ in range(25):
                store.list_objects()
                store.traverse_subgraph("apu_primary_01", depth=2)
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(4)]
    threads += [threading.Thread(target=reader) for _ in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    assert errors == []
    for i in range(4):
        obj = store.get_object(f"worker_obj_{i}")
        assert obj is not None
        assert obj.object_version == 10
        assert obj.properties["step"] == 9


# ---------------------------------------------------------------------------
# Hypothesis property-based tests against a mathematical bi-temporal oracle
# ---------------------------------------------------------------------------


def _grid_ts(step: int) -> str:
    return (datetime(2020, 5, 1, tzinfo=timezone.utc) + timedelta(hours=step)).isoformat()


@st.composite
def _bitemporal_ops(draw: st.DrawFn) -> list[dict[str, Any]]:
    """Generate a sequence of upsert_object and late_update operations on integer hour grids."""
    n_ops = draw(st.integers(min_value=1, max_value=12))
    ops: list[dict[str, Any]] = []
    # First op is always an initial upsert so the object exists
    vf0 = draw(st.integers(min_value=0, max_value=8))
    vt0 = draw(st.one_of(st.none(), st.integers(min_value=vf0 + 1, max_value=12)))
    ops.append({"kind": "upsert", "vf": vf0, "vt": vt0, "val": 100})

    for idx in range(1, n_ops):
        kind = draw(st.sampled_from(["upsert", "late"]))
        vf = draw(st.integers(min_value=0, max_value=10))
        vt = draw(st.one_of(st.none(), st.integers(min_value=vf + 1, max_value=12)))
        ops.append({"kind": kind, "vf": vf, "vt": vt, "val": 100 + idx})
    return ops


@settings(max_examples=50, deadline=None)
@given(ops=_bitemporal_ops())
def test_hypothesis_bitemporal_replay_matches_reference_oracle(ops: list[dict[str, Any]]) -> None:
    """For ANY sequence of normal + late out-of-order updates:
    1. Point-in-time replay at every (valid_time, tx_time) matches the exact reference oracle.
    2. At every tx_time, active valid-time slices are strictly non-overlapping.
    3. Prior tx_time beliefs are never mutated by subsequent writes.
    """
    store = BiTemporalOntologyStore()
    # Reference oracle: for each tx_step, store a dict[valid_hour -> val | None]
    oracle_snapshots: dict[int, dict[int, int | None]] = {}
    current_grid: dict[int, int | None] = {h: None for h in range(14)}

    for tx_step, op in enumerate(ops, start=1):
        tx_iso = _grid_ts(tx_step * 10)
        vf_iso = _grid_ts(op["vf"])
        vt_iso = _grid_ts(op["vt"]) if op["vt"] is not None else None

        if op["kind"] == "upsert":
            store.upsert_object(
                OntologyObject(
                    object_id="asset_x",
                    object_type=ObjectType.COMPRESSOR,
                    valid_from=vf_iso,
                    valid_to=vt_iso,
                    properties={"val": op["val"], "tag": f"u{tx_step}"},
                ),
                as_of_tx=tx_iso,
            )
        else:
            store.ingest_late_update(
                object_id="asset_x",
                properties_patch={"val": op["val"]},
                valid_from=vf_iso,
                valid_to=vt_iso,
                as_of_tx=tx_iso,
            )

        # Update pure-Python oracle grid for half-open [vf, vt)
        upper = op["vt"] if op["vt"] is not None else 14
        for h in range(op["vf"], upper):
            current_grid[h] = op["val"]
        oracle_snapshots[tx_step] = dict(current_grid)

        # Structural invariant: active slices at this tx_step must be pairwise disjoint
        rows = store.conn.execute(
            """
            SELECT valid_from, valid_to FROM ontology_objects
            WHERE object_id = 'asset_x' AND tx_to IS NULL
            ORDER BY valid_from ASC
            """
        ).fetchall()
        for prev_row, next_row in zip(rows, rows[1:]):
            assert prev_row["valid_to"] is not None
            assert prev_row["valid_to"] <= next_row["valid_from"]

    # After ALL writes finish, verify FULL 2D bi-temporal grid replay against the oracle!
    for tx_step, expected_grid in oracle_snapshots.items():
        tx_query = _grid_ts(tx_step * 10)
        for h in range(14):
            got = store.get_object("asset_x", as_of_valid=_grid_ts(h), as_of_tx=tx_query)
            expected_val = expected_grid[h]
            if expected_val is None:
                assert got is None, f"Expected None at tx={tx_step}, valid={h}, got {got}"
            else:
                assert got is not None, f"Expected {expected_val} at tx={tx_step}, valid={h}"
                assert got.properties["val"] == expected_val


@settings(max_examples=30, deadline=None)
@given(
    intervals=st.lists(
        st.tuples(
            st.integers(min_value=0, max_value=8),
            st.one_of(st.none(), st.integers(min_value=1, max_value=10)),
            st.sampled_from(["target_a", "target_b", "target_c"]),
        ).filter(lambda x: x[1] is None or x[1] > x[0]),
        min_size=1,
        max_size=8,
    )
)
def test_hypothesis_bitemporal_links_replay(
    intervals: list[tuple[int, int | None, str]],
) -> None:
    store = BiTemporalOntologyStore()
    oracle: dict[int, dict[int, str | None]] = {}
    cur: dict[int, str | None] = {h: None for h in range(12)}

    for tx_step, (vf, vt, target) in enumerate(intervals, start=1):
        store.upsert_link(
            OntologyLink(
                link_id="lnk_1",
                link_type="DRIVES",
                source_id="src_1",
                target_id=target,
                valid_from=_grid_ts(vf),
                valid_to=_grid_ts(vt) if vt is not None else None,
            ),
            as_of_tx=_grid_ts(tx_step * 10),
        )
        upper = vt if vt is not None else 12
        for h in range(vf, upper):
            cur[h] = target
        oracle[tx_step] = dict(cur)

    for tx_step, expected in oracle.items():
        tx_q = _grid_ts(tx_step * 10)
        for h in range(12):
            links = store.list_links(source_id="src_1", as_of_valid=_grid_ts(h), as_of_tx=tx_q)
            if expected[h] is None:
                assert links == []
            else:
                assert len(links) == 1
                assert links[0].target_id == expected[h]
