"""Bi-temporal Operational Ontology store (SQLite, Postgres-portable DDL) and ISA-95 MetroPT skid seeder."""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

from fieldgraph.types import (
    ObjectType,
    OntologyLink,
    OntologyObject,
    Provenance,
    StaleVersionError,
    parse_iso,
    utc_now,
)

__all__ = ["BiTemporalOntologyStore", "seed_metropt_skid"]


def _norm_ts(val: str | datetime) -> str:
    """Normalize an ISO-8601 string or datetime to canonical UTC ISO-8601.

    Python's ``datetime.isoformat()`` in UTC is strictly order-preserving under
    standard lexicographical TEXT comparison (``'+'`` ASCII 43 < ``'.'`` ASCII 46,
    and fractional seconds are always 6-digit zero-padded when non-zero).
    """
    return parse_iso(val).astimezone(timezone.utc).isoformat()


def _norm_ts_opt(val: str | datetime | None) -> str | None:
    if val is None:
        return None
    return _norm_ts(val)


def _validate_interval(valid_from: str, valid_to: str | None) -> None:
    if valid_to is not None and valid_to <= valid_from:
        raise ValueError(
            f"valid_to ({valid_to}) must be strictly greater than valid_from ({valid_from})"
        )


def _intervals_overlap(
    a_from: str,
    a_to: str | None,
    b_from: str,
    b_to: str | None,
) -> bool:
    """Return True iff half-open intervals [a_from, a_to) and [b_from, b_to) intersect."""
    return (b_to is None or a_from < b_to) and (a_to is None or b_from < a_to)


def _row_to_object(row: sqlite3.Row) -> OntologyObject:
    return OntologyObject(
        object_id=row["object_id"],
        object_type=ObjectType(row["object_type"]),
        object_version=int(row["object_version"]),
        valid_from=row["valid_from"],
        valid_to=row["valid_to"],
        tx_from=row["tx_from"],
        tx_to=row["tx_to"],
        properties=json.loads(row["properties_json"]),
        provenance=Provenance.model_validate_json(row["provenance_json"]),
    )


def _row_to_link(row: sqlite3.Row) -> OntologyLink:
    return OntologyLink(
        link_id=row["link_id"],
        link_type=row["link_type"],
        source_id=row["source_id"],
        target_id=row["target_id"],
        valid_from=row["valid_from"],
        valid_to=row["valid_to"],
        tx_from=row["tx_from"],
        tx_to=row["tx_to"],
        properties=json.loads(row["properties_json"]),
        provenance=Provenance.model_validate_json(row["provenance_json"]),
    )


class BiTemporalOntologyStore:
    """Thread-safe bi-temporal graph store tracking valid-time and transaction-time.

    Every mutation preserves full transaction-time history: prior belief rows are
    never overwritten in place (they are closed via ``tx_to = tx_now``), and any
    partially overlapped valid-time intervals are cleanly split into disjoint
    pre- and post-slices at ``tx_from = tx_now``.
    """

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path: str = str(db_path)
        self._is_memory: bool = self.db_path == ":memory:" or self.db_path.startswith("file::memory:")
        if not self._is_memory:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        self.lock = threading.RLock()
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._last_auto_tx: datetime | None = None
        self._sp_counter: int = 0
        self._tx_depth: int = 0

        with self.lock:
            self.conn.execute("PRAGMA foreign_keys=ON")
            if not self._is_memory:
                self.conn.execute("PRAGMA journal_mode=WAL")
            self._init_schema()

    def _init_schema(self) -> None:
        with self.conn:
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS ontology_objects (
                    row_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    object_id TEXT NOT NULL,
                    object_type TEXT NOT NULL,
                    object_version INTEGER NOT NULL,
                    valid_from TEXT NOT NULL,
                    valid_to TEXT,
                    tx_from TEXT NOT NULL,
                    tx_to TEXT,
                    properties_json TEXT NOT NULL,
                    provenance_json TEXT NOT NULL
                );

                CREATE UNIQUE INDEX IF NOT EXISTS idx_ontology_objects_uniq
                    ON ontology_objects (object_id, object_version, tx_from, valid_from);

                CREATE INDEX IF NOT EXISTS idx_ontology_objects_lookup
                    ON ontology_objects (object_id, tx_to, valid_to, valid_from);

                CREATE INDEX IF NOT EXISTS idx_ontology_objects_type
                    ON ontology_objects (object_type, tx_to, valid_from);

                CREATE TABLE IF NOT EXISTS ontology_links (
                    row_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    link_id TEXT NOT NULL,
                    link_type TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    valid_from TEXT NOT NULL,
                    valid_to TEXT,
                    tx_from TEXT NOT NULL,
                    tx_to TEXT,
                    properties_json TEXT NOT NULL,
                    provenance_json TEXT NOT NULL
                );

                CREATE UNIQUE INDEX IF NOT EXISTS idx_ontology_links_uniq
                    ON ontology_links (link_id, tx_from, valid_from);

                CREATE INDEX IF NOT EXISTS idx_ontology_links_id
                    ON ontology_links (link_id, tx_to, valid_from);

                CREATE INDEX IF NOT EXISTS idx_ontology_links_src
                    ON ontology_links (source_id, tx_to, valid_from);

                CREATE INDEX IF NOT EXISTS idx_ontology_links_tgt
                    ON ontology_links (target_id, tx_to, valid_from);
                """
            )

    def close(self) -> None:
        with self.lock:
            self.conn.close()

    def __enter__(self) -> BiTemporalOntologyStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Run a multi-statement atomic transaction (nestable via SQLite SAVEPOINT)."""
        with self.lock:
            if self._tx_depth > 0 or self.conn.in_transaction:
                sp_name = f"sp_ontology_{self._sp_counter}"
                self._sp_counter += 1
                self.conn.execute(f"SAVEPOINT {sp_name}")
                self._tx_depth += 1
                try:
                    yield
                    self.conn.execute(f"RELEASE SAVEPOINT {sp_name}")
                except Exception:
                    self.conn.execute(f"ROLLBACK TO SAVEPOINT {sp_name}")
                    self.conn.execute(f"RELEASE SAVEPOINT {sp_name}")
                    raise
                finally:
                    self._tx_depth -= 1
            else:
                self._tx_depth += 1
                try:
                    with self.conn:
                        self.conn.execute("BEGIN")
                        yield
                finally:
                    self._tx_depth -= 1

    _transaction = transaction

    def _resolve_tx(self, as_of_tx: str | None) -> str:
        if as_of_tx is not None:
            return _norm_ts(as_of_tx)
        now = utc_now()
        if self._last_auto_tx is not None and now <= self._last_auto_tx:
            now = self._last_auto_tx + timedelta(microseconds=1)
        self._last_auto_tx = now
        return now.astimezone(timezone.utc).isoformat()

    def _insert_object_row(
        self,
        *,
        object_id: str,
        object_type: str,
        object_version: int,
        valid_from: str,
        valid_to: str | None,
        tx_from: str,
        tx_to: str | None,
        properties_json: str,
        provenance_json: str,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO ontology_objects (
                object_id, object_type, object_version,
                valid_from, valid_to, tx_from, tx_to,
                properties_json, provenance_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                object_id,
                object_type,
                object_version,
                valid_from,
                valid_to,
                tx_from,
                tx_to,
                properties_json,
                provenance_json,
            ),
        )

    def _insert_link_row(
        self,
        *,
        link_id: str,
        link_type: str,
        source_id: str,
        target_id: str,
        valid_from: str,
        valid_to: str | None,
        tx_from: str,
        tx_to: str | None,
        properties_json: str,
        provenance_json: str,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO ontology_links (
                link_id, link_type, source_id, target_id,
                valid_from, valid_to, tx_from, tx_to,
                properties_json, provenance_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                link_id,
                link_type,
                source_id,
                target_id,
                valid_from,
                valid_to,
                tx_from,
                tx_to,
                properties_json,
                provenance_json,
            ),
        )

    def _apply_object_slice(
        self,
        *,
        object_id: str,
        object_type: ObjectType,
        new_version: int,
        valid_from: str,
        valid_to: str | None,
        tx_now: str,
        properties: dict[str, Any],
        provenance: Provenance,
    ) -> OntologyObject:
        live_rows = self.conn.execute(
            """
            SELECT * FROM ontology_objects
            WHERE object_id = ? AND tx_to IS NULL
            ORDER BY valid_from ASC, row_id ASC
            """,
            (object_id,),
        ).fetchall()

        overlapping = [
            row
            for row in live_rows
            if _intervals_overlap(row["valid_from"], row["valid_to"], valid_from, valid_to)
        ]

        for row in overlapping:
            if tx_now < row["tx_from"]:
                raise ValueError(
                    f"Transaction time {tx_now} cannot precede existing tx_from {row['tx_from']} "
                    f"for object {object_id}"
                )

        # Close overlapping live rows (or delete if overwritten at exact same tx instant)
        for row in overlapping:
            if row["tx_from"] == tx_now:
                self.conn.execute(
                    "DELETE FROM ontology_objects WHERE row_id = ?",
                    (row["row_id"],),
                )
            else:
                self.conn.execute(
                    "UPDATE ontology_objects SET tx_to = ? WHERE row_id = ?",
                    (tx_now, row["row_id"]),
                )

        # Preserve non-overlapping pre-slices and post-slices at tx_from = tx_now
        for row in overlapping:
            s_from: str = row["valid_from"]
            s_to: str | None = row["valid_to"]

            if s_from < valid_from:
                self._insert_object_row(
                    object_id=row["object_id"],
                    object_type=row["object_type"],
                    object_version=int(row["object_version"]),
                    valid_from=s_from,
                    valid_to=valid_from,
                    tx_from=tx_now,
                    tx_to=None,
                    properties_json=row["properties_json"],
                    provenance_json=row["provenance_json"],
                )

            if valid_to is not None and (s_to is None or valid_to < s_to):
                self._insert_object_row(
                    object_id=row["object_id"],
                    object_type=row["object_type"],
                    object_version=int(row["object_version"]),
                    valid_from=valid_to,
                    valid_to=s_to,
                    tx_from=tx_now,
                    tx_to=None,
                    properties_json=row["properties_json"],
                    provenance_json=row["provenance_json"],
                )

        props_json = json.dumps(properties, sort_keys=True)
        prov_json = provenance.model_dump_json()
        self._insert_object_row(
            object_id=object_id,
            object_type=object_type.value,
            object_version=new_version,
            valid_from=valid_from,
            valid_to=valid_to,
            tx_from=tx_now,
            tx_to=None,
            properties_json=props_json,
            provenance_json=prov_json,
        )

        return OntologyObject(
            object_id=object_id,
            object_type=object_type,
            object_version=new_version,
            valid_from=valid_from,
            valid_to=valid_to,
            tx_from=tx_now,
            tx_to=None,
            properties=dict(properties),
            provenance=provenance.model_copy(deep=True),
        )

    def upsert_object(
        self,
        obj: OntologyObject,
        expected_version: int | None = None,
        as_of_tx: str | None = None,
    ) -> OntologyObject:
        """Insert or update an ontology object with optimistic concurrency and bi-temporal history."""
        valid_from = _norm_ts(obj.valid_from)
        valid_to = _norm_ts_opt(obj.valid_to)
        _validate_interval(valid_from, valid_to)

        with self.lock:
            tx_now = self._resolve_tx(as_of_tx)
            with self._transaction():
                current_row = self.conn.execute(
                    """
                    SELECT * FROM ontology_objects
                    WHERE object_id = ? AND tx_to IS NULL
                    ORDER BY CASE WHEN valid_to IS NULL THEN 1 ELSE 0 END DESC,
                             valid_from DESC,
                             row_id DESC
                    LIMIT 1
                    """,
                    (obj.object_id,),
                ).fetchone()

                if expected_version is not None:
                    if current_row is None:
                        if expected_version != 0:
                            raise StaleVersionError(
                                f"Object '{obj.object_id}' does not exist, "
                                f"but expected_version={expected_version}"
                            )
                    elif int(current_row["object_version"]) != expected_version:
                        raise StaleVersionError(
                            f"Stale version for '{obj.object_id}': "
                            f"expected {expected_version}, current is {current_row['object_version']}"
                        )

                max_ver_row = self.conn.execute(
                    "SELECT MAX(object_version) AS max_v FROM ontology_objects WHERE object_id = ?",
                    (obj.object_id,),
                ).fetchone()
                max_v = max_ver_row["max_v"] if max_ver_row is not None else None
                new_version = 1 if max_v is None else int(max_v) + 1

                return self._apply_object_slice(
                    object_id=obj.object_id,
                    object_type=obj.object_type,
                    new_version=new_version,
                    valid_from=valid_from,
                    valid_to=valid_to,
                    tx_now=tx_now,
                    properties=dict(obj.properties),
                    provenance=obj.provenance,
                )

    def ingest_late_update(
        self,
        object_id: str,
        properties_patch: dict[str, Any],
        valid_from: str,
        valid_to: str | None = None,
        provenance: Provenance | None = None,
        as_of_tx: str | None = None,
    ) -> OntologyObject:
        """Ingest a late-arriving OT update without erasing earlier transaction-time beliefs.

        Overlapping currently-live slices are closed at ``tx_now``, their untouched
        pre- and post-valid-time portions are re-emitted under ``tx_from = tx_now``,
        and the patched slice ``[valid_from, valid_to)`` is recorded as
        ``object_version = max_version + 1``.
        """
        vf = _norm_ts(valid_from)
        vt = _norm_ts_opt(valid_to)
        _validate_interval(vf, vt)

        with self.lock:
            tx_now = self._resolve_tx(as_of_tx)
            with self._transaction():
                live_rows = self.conn.execute(
                    """
                    SELECT * FROM ontology_objects
                    WHERE object_id = ? AND tx_to IS NULL
                    ORDER BY valid_from ASC, row_id ASC
                    """,
                    (object_id,),
                ).fetchall()

                if not live_rows:
                    raise KeyError(f"Object '{object_id}' not found in ontology store")

                # Choose base slice for inheriting object_type, properties, and provenance:
                # 1. Slice covering valid_from; 2. First overlapping slice; 3. Earliest live slice.
                base_row: sqlite3.Row | None = None
                for row in live_rows:
                    if row["valid_from"] <= vf and (row["valid_to"] is None or row["valid_to"] > vf):
                        base_row = row
                        break
                if base_row is None:
                    for row in live_rows:
                        if _intervals_overlap(row["valid_from"], row["valid_to"], vf, vt):
                            base_row = row
                            break
                if base_row is None:
                    base_row = live_rows[0]

                base_props: dict[str, Any] = json.loads(base_row["properties_json"])
                merged_props = {**base_props, **properties_patch}

                if provenance is not None:
                    prov = provenance
                else:
                    base_prov = Provenance.model_validate_json(base_row["provenance_json"])
                    prov = base_prov.model_copy(update={"ingested_at": tx_now})

                max_ver_row = self.conn.execute(
                    "SELECT MAX(object_version) AS max_v FROM ontology_objects WHERE object_id = ?",
                    (object_id,),
                ).fetchone()
                new_version = int(max_ver_row["max_v"]) + 1

                return self._apply_object_slice(
                    object_id=object_id,
                    object_type=ObjectType(base_row["object_type"]),
                    new_version=new_version,
                    valid_from=vf,
                    valid_to=vt,
                    tx_now=tx_now,
                    properties=merged_props,
                    provenance=prov,
                )

    def get_object(
        self,
        object_id: str,
        as_of_valid: str | None = None,
        as_of_tx: str | None = None,
    ) -> OntologyObject | None:
        """Retrieve an object's state at an optional (valid_time, tx_time) coordinate."""
        v = _norm_ts_opt(as_of_valid)
        t = _norm_ts_opt(as_of_tx)

        clauses = ["object_id = ?"]
        params: list[Any] = [object_id]

        if t is None:
            clauses.append("tx_to IS NULL")
        else:
            clauses.append("tx_from <= ? AND (tx_to IS NULL OR tx_to > ?)")
            params.extend([t, t])

        if v is not None:
            clauses.append("valid_from <= ? AND (valid_to IS NULL OR valid_to > ?)")
            params.extend([v, v])
            order_by = "valid_from DESC, tx_from DESC, row_id DESC"
        else:
            order_by = (
                "CASE WHEN valid_to IS NULL THEN 1 ELSE 0 END DESC, "
                "valid_from DESC, tx_from DESC, row_id DESC"
            )

        sql = (
            f"SELECT * FROM ontology_objects WHERE {' AND '.join(clauses)} "
            f"ORDER BY {order_by} LIMIT 1"
        )
        with self.lock:
            row = self.conn.execute(sql, params).fetchone()
        return _row_to_object(row) if row is not None else None

    def list_objects(
        self,
        object_type: ObjectType | str | None = None,
        as_of_valid: str | None = None,
        as_of_tx: str | None = None,
    ) -> list[OntologyObject]:
        """List all objects visible at an optional (valid_time, tx_time) coordinate."""
        v = _norm_ts_opt(as_of_valid)
        t = _norm_ts_opt(as_of_tx)

        clauses: list[str] = []
        params: list[Any] = []

        if t is None:
            clauses.append("tx_to IS NULL")
        else:
            clauses.append("tx_from <= ? AND (tx_to IS NULL OR tx_to > ?)")
            params.extend([t, t])

        if v is not None:
            if object_type is not None:
                type_val = (
                    object_type.value if isinstance(object_type, ObjectType) else str(object_type)
                )
                clauses.append("object_type = ?")
                params.append(type_val)
            clauses.append("valid_from <= ? AND (valid_to IS NULL OR valid_to > ?)")
            params.extend([v, v])
            where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            sql = f"""
                SELECT * FROM (
                    SELECT *,
                           ROW_NUMBER() OVER (
                               PARTITION BY object_id
                               ORDER BY valid_from DESC, tx_from DESC, row_id DESC
                           ) AS rn
                    FROM ontology_objects
                    {where_sql}
                ) ranked
                WHERE rn = 1
                ORDER BY object_id ASC
            """
        else:
            where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            outer_clauses = ["rn = 1"]
            if object_type is not None:
                type_val = (
                    object_type.value if isinstance(object_type, ObjectType) else str(object_type)
                )
                outer_clauses.append("object_type = ?")
                params.append(type_val)
            sql = f"""
                SELECT * FROM (
                    SELECT *,
                           ROW_NUMBER() OVER (
                               PARTITION BY object_id
                               ORDER BY CASE WHEN valid_to IS NULL THEN 1 ELSE 0 END DESC,
                                        valid_from DESC, tx_from DESC, row_id DESC
                           ) AS rn
                    FROM ontology_objects
                    {where_sql}
                ) ranked
                WHERE {' AND '.join(outer_clauses)}
                ORDER BY object_id ASC
            """

        with self.lock:
            rows = self.conn.execute(sql, params).fetchall()
        return [_row_to_object(r) for r in rows]

    def get_current_version(self, object_id: str) -> int | None:
        """Return the current live version of an object, or None if not present."""
        obj = self.get_object(object_id)
        return obj.object_version if obj is not None else None

    def object_history(self, object_id: str) -> list[OntologyObject]:
        """Return all bi-temporal rows for an object ordered by (tx_from, valid_from)."""
        with self.lock:
            rows = self.conn.execute(
                """
                SELECT * FROM ontology_objects
                WHERE object_id = ?
                ORDER BY tx_from ASC, valid_from ASC, row_id ASC
                """,
                (object_id,),
            ).fetchall()
        return [_row_to_object(r) for r in rows]

    def upsert_link(
        self,
        link: OntologyLink,
        as_of_tx: str | None = None,
    ) -> OntologyLink:
        """Insert or update a bi-temporal link, preserving full valid-time and tx-time history."""
        valid_from = _norm_ts(link.valid_from)
        valid_to = _norm_ts_opt(link.valid_to)
        _validate_interval(valid_from, valid_to)

        with self.lock:
            tx_now = self._resolve_tx(as_of_tx)
            with self._transaction():
                live_rows = self.conn.execute(
                    """
                    SELECT * FROM ontology_links
                    WHERE link_id = ? AND tx_to IS NULL
                    ORDER BY valid_from ASC, row_id ASC
                    """,
                    (link.link_id,),
                ).fetchall()

                overlapping = [
                    row
                    for row in live_rows
                    if _intervals_overlap(row["valid_from"], row["valid_to"], valid_from, valid_to)
                ]

                for row in overlapping:
                    if tx_now < row["tx_from"]:
                        raise ValueError(
                            f"Transaction time {tx_now} cannot precede existing tx_from {row['tx_from']} "
                            f"for link {link.link_id}"
                        )

                for row in overlapping:
                    if row["tx_from"] == tx_now:
                        self.conn.execute(
                            "DELETE FROM ontology_links WHERE row_id = ?",
                            (row["row_id"],),
                        )
                    else:
                        self.conn.execute(
                            "UPDATE ontology_links SET tx_to = ? WHERE row_id = ?",
                            (tx_now, row["row_id"]),
                        )

                for row in overlapping:
                    s_from: str = row["valid_from"]
                    s_to: str | None = row["valid_to"]

                    if s_from < valid_from:
                        self._insert_link_row(
                            link_id=row["link_id"],
                            link_type=row["link_type"],
                            source_id=row["source_id"],
                            target_id=row["target_id"],
                            valid_from=s_from,
                            valid_to=valid_from,
                            tx_from=tx_now,
                            tx_to=None,
                            properties_json=row["properties_json"],
                            provenance_json=row["provenance_json"],
                        )

                    if valid_to is not None and (s_to is None or valid_to < s_to):
                        self._insert_link_row(
                            link_id=row["link_id"],
                            link_type=row["link_type"],
                            source_id=row["source_id"],
                            target_id=row["target_id"],
                            valid_from=valid_to,
                            valid_to=s_to,
                            tx_from=tx_now,
                            tx_to=None,
                            properties_json=row["properties_json"],
                            provenance_json=row["provenance_json"],
                        )

                props_json = json.dumps(link.properties, sort_keys=True)
                prov_json = link.provenance.model_dump_json()
                self._insert_link_row(
                    link_id=link.link_id,
                    link_type=link.link_type,
                    source_id=link.source_id,
                    target_id=link.target_id,
                    valid_from=valid_from,
                    valid_to=valid_to,
                    tx_from=tx_now,
                    tx_to=None,
                    properties_json=props_json,
                    provenance_json=prov_json,
                )

                return OntologyLink(
                    link_id=link.link_id,
                    link_type=link.link_type,
                    source_id=link.source_id,
                    target_id=link.target_id,
                    valid_from=valid_from,
                    valid_to=valid_to,
                    tx_from=tx_now,
                    tx_to=None,
                    properties=dict(link.properties),
                    provenance=link.provenance.model_copy(deep=True),
                )

    def list_links(
        self,
        source_id: str | None = None,
        target_id: str | None = None,
        link_type: str | None = None,
        as_of_valid: str | None = None,
        as_of_tx: str | None = None,
    ) -> list[OntologyLink]:
        """List bi-temporal links matching optional endpoint, type, and temporal filters."""
        v = _norm_ts_opt(as_of_valid)
        t = _norm_ts_opt(as_of_tx)

        clauses: list[str] = []
        params: list[Any] = []

        if t is None:
            clauses.append("tx_to IS NULL")
        else:
            clauses.append("tx_from <= ? AND (tx_to IS NULL OR tx_to > ?)")
            params.extend([t, t])

        if v is not None:
            if source_id is not None:
                clauses.append("source_id = ?")
                params.append(source_id)
            if target_id is not None:
                clauses.append("target_id = ?")
                params.append(target_id)
            if link_type is not None:
                clauses.append("link_type = ?")
                params.append(link_type)
            clauses.append("valid_from <= ? AND (valid_to IS NULL OR valid_to > ?)")
            params.extend([v, v])
            where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            sql = f"""
                SELECT * FROM (
                    SELECT *,
                           ROW_NUMBER() OVER (
                               PARTITION BY link_id
                               ORDER BY valid_from DESC, tx_from DESC, row_id DESC
                           ) AS rn
                    FROM ontology_links
                    {where_sql}
                ) ranked
                WHERE rn = 1
                ORDER BY link_id ASC
            """
        else:
            where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            outer_clauses = ["rn = 1"]
            if source_id is not None:
                outer_clauses.append("source_id = ?")
                params.append(source_id)
            if target_id is not None:
                outer_clauses.append("target_id = ?")
                params.append(target_id)
            if link_type is not None:
                outer_clauses.append("link_type = ?")
                params.append(link_type)
            sql = f"""
                SELECT * FROM (
                    SELECT *,
                           ROW_NUMBER() OVER (
                               PARTITION BY link_id
                               ORDER BY CASE WHEN valid_to IS NULL THEN 1 ELSE 0 END DESC,
                                        valid_from DESC, tx_from DESC, row_id DESC
                           ) AS rn
                    FROM ontology_links
                    {where_sql}
                ) ranked
                WHERE {' AND '.join(outer_clauses)}
                ORDER BY link_id ASC
            """

        with self.lock:
            rows = self.conn.execute(sql, params).fetchall()
        return [_row_to_link(r) for r in rows]

    def snapshot_at(self, as_of_valid: str, as_of_tx: str) -> dict[str, Any]:
        """Return a complete bi-temporal snapshot of objects and links at (as_of_valid, as_of_tx)."""
        v = _norm_ts(as_of_valid)
        t = _norm_ts(as_of_tx)
        with self.lock:
            objects = self.list_objects(as_of_valid=v, as_of_tx=t)
            links = self.list_links(as_of_valid=v, as_of_tx=t)
        return {
            "as_of_valid": v,
            "as_of_tx": t,
            "objects": objects,
            "links": links,
        }

    def traverse_subgraph(
        self,
        root_id: str,
        depth: int = 3,
        as_of_valid: str | None = None,
        as_of_tx: str | None = None,
    ) -> dict[str, Any]:
        """Breadth-first traverse outgoing and incoming links up to ``depth`` hops."""
        v = _norm_ts_opt(as_of_valid)
        t = _norm_ts_opt(as_of_tx)

        with self.lock:
            root = self.get_object(root_id, as_of_valid=v, as_of_tx=t)
            if root is None:
                return {"root_id": root_id, "objects": [], "links": []}

            visited_objs: dict[str, OntologyObject] = {root_id: root}
            visited_links: dict[str, OntologyLink] = {}
            frontier: list[str] = [root_id]

            for _ in range(max(0, depth)):
                if not frontier:
                    break
                next_frontier: list[str] = []
                for node_id in frontier:
                    outgoing = self.list_links(source_id=node_id, as_of_valid=v, as_of_tx=t)
                    incoming = self.list_links(target_id=node_id, as_of_valid=v, as_of_tx=t)
                    for lnk in (*outgoing, *incoming):
                        neighbor_id = lnk.target_id if lnk.source_id == node_id else lnk.source_id
                        neighbor = visited_objs.get(neighbor_id)
                        if neighbor is None:
                            neighbor = self.get_object(neighbor_id, as_of_valid=v, as_of_tx=t)
                        if neighbor is None:
                            continue
                        visited_links[lnk.link_id] = lnk
                        if neighbor_id not in visited_objs:
                            visited_objs[neighbor_id] = neighbor
                            next_frontier.append(neighbor_id)
                frontier = next_frontier

        return {
            "root_id": root_id,
            "objects": sorted(visited_objs.values(), key=lambda o: o.object_id),
            "links": sorted(visited_links.values(), key=lambda lk: lk.link_id),
        }


def seed_metropt_skid(
    store: BiTemporalOntologyStore,
    as_of_valid: str = "2020-04-01T00:00:00+00:00",
    as_of_tx: str | None = None,
) -> dict[str, str]:
    """Seed an ISA-95 / ISO-14224 railway Air Production Unit (APU) skid into ``store``.

    Returns a mapping of logical entity roles to their canonical ontology ``object_id``.
    """
    vf = _norm_ts(as_of_valid)
    with store.lock:
        tx = store._resolve_tx(as_of_tx)

    def _prov(source: str, raw_tag: str | None = None, record_id: str | None = None) -> Provenance:
        return Provenance(
            source_system=source,
            raw_tag=raw_tag,
            record_id=record_id,
            ingested_at=tx,
        )

    objects: list[OntologyObject] = [
        # ISA-95 Asset Hierarchy
        OntologyObject(
            object_id="plant_porto_depot",
            object_type=ObjectType.PLANT,
            valid_from=vf,
            properties={
                "name": "Porto Metro Maintenance Depot",
                "site_code": "OPO-DEPOT-01",
                "isa95_level": "SITE",
                "timezone": "UTC",
            },
            provenance=_prov("erp_asset_registry", record_id="SITE-OPO-01"),
        ),
        OntologyObject(
            object_id="line_tr04",
            object_type=ObjectType.LINE,
            valid_from=vf,
            properties={
                "name": "Trainset TR-04 Pneumatic Brake Line",
                "isa95_level": "AREA",
                "fleet_class": "MetroPT-APU",
            },
            provenance=_prov("erp_asset_registry", record_id="LINE-TR04"),
        ),
        OntologyObject(
            object_id="skid_apu_01",
            object_type=ObjectType.SKID,
            valid_from=vf,
            properties={
                "name": "Air Production Unit Skid 01",
                "isa95_level": "PROCESS_CELL",
                "redundancy_group": "apu_skid_01",
                "redundancy_mode": "N+1",
            },
            provenance=_prov("erp_asset_registry", record_id="SKID-APU-01"),
        ),
        # Compressors (Primary + Redundant Standby)
        OntologyObject(
            object_id="apu_primary_01",
            object_type=ObjectType.COMPRESSOR,
            valid_from=vf,
            properties={
                "name": "Primary Screw Compressor APU-01",
                "status": "RUNNING",
                "redundancy_group": "apu_skid_01",
                "unplanned_outage_cost_usd": 18500.0,
                "planned_maintenance_cost_usd": 2400.0,
                "iso14224_class": "CE-ROTARY-SCREW",
                "nominal_tp3_bar": 8.9,
                "max_oil_temp_c": 85.0,
            },
            provenance=_prov("cmms_iso14224", record_id="EQ-APU-01A"),
        ),
        OntologyObject(
            object_id="apu_backup_01",
            object_type=ObjectType.COMPRESSOR,
            valid_from=vf,
            properties={
                "name": "Backup Screw Compressor APU-01B",
                "status": "STANDBY",
                "redundancy_group": "apu_skid_01",
                "unplanned_outage_cost_usd": 18500.0,
                "planned_maintenance_cost_usd": 2400.0,
                "iso14224_class": "CE-ROTARY-SCREW",
                "nominal_tp3_bar": 8.9,
                "max_oil_temp_c": 85.0,
            },
            provenance=_prov("cmms_iso14224", record_id="EQ-APU-01B"),
        ),
        # Drive Motor & VFD
        OntologyObject(
            object_id="motor_apu_01",
            object_type=ObjectType.MOTOR,
            valid_from=vf,
            properties={
                "name": "APU Primary Drive Motor 15kW",
                "rated_power_kw": 15.0,
                "rated_current_a": 9.5,
                "status": "RUNNING",
                "phases": 3,
                "rated_voltage_v": 400.0,
            },
            provenance=_prov("cmms_iso14224", record_id="EQ-MOT-01"),
        ),
        OntologyObject(
            object_id="vfd_apu_01",
            object_type=ObjectType.VFD,
            valid_from=vf,
            properties={
                "name": "APU Primary Variable Frequency Drive",
                "setpoint_hz": 50.0,
                "interlock_enabled": True,
                "status": "RUNNING",
                "min_hz": 25.0,
                "max_hz": 60.0,
            },
            provenance=_prov("scada_plc", raw_tag="PLC.APU01.VFD_CTRL", record_id="EQ-VFD-01"),
        ),
        # Key Telemetry Sensors with Explicit Raw PLC Tag Provenance
        OntologyObject(
            object_id="sensor_tp2",
            object_type=ObjectType.SENSOR,
            valid_from=vf,
            properties={
                "metric": "TP2",
                "unit": "bar",
                "description": "Compressor discharge pressure",
                "health": "OK",
                "nominal_min": 0.0,
                "nominal_max": 10.5,
            },
            provenance=_prov("metropt_plc", raw_tag="PLC.APU01.TP2", record_id="TAG-TP2"),
        ),
        OntologyObject(
            object_id="sensor_tp3",
            object_type=ObjectType.SENSOR,
            valid_from=vf,
            properties={
                "metric": "TP3",
                "unit": "bar",
                "description": "Pneumatic panel reservoir pressure",
                "health": "OK",
                "nominal_min": 7.5,
                "nominal_max": 10.5,
            },
            provenance=_prov("metropt_plc", raw_tag="PLC.APU01.TP3", record_id="TAG-TP3"),
        ),
        OntologyObject(
            object_id="sensor_oil_temp",
            object_type=ObjectType.SENSOR,
            valid_from=vf,
            properties={
                "metric": "Oil_temperature",
                "unit": "C",
                "description": "Compressor lubricating oil temperature",
                "health": "OK",
                "nominal_min": 45.0,
                "nominal_max": 82.0,
            },
            provenance=_prov(
                "metropt_plc",
                raw_tag="PLC.APU01.Oil_temperature",
                record_id="TAG-OIL-TEMP",
            ),
        ),
        OntologyObject(
            object_id="sensor_motor_current",
            object_type=ObjectType.SENSOR,
            valid_from=vf,
            properties={
                "metric": "Motor_current",
                "unit": "A",
                "description": "Three-phase drive motor current",
                "health": "OK",
                "nominal_min": 0.0,
                "nominal_max": 9.5,
            },
            provenance=_prov(
                "metropt_plc",
                raw_tag="PLC.APU01.Motor_current",
                record_id="TAG-MOT-CURR",
            ),
        ),
        OntologyObject(
            object_id="sensor_lps",
            object_type=ObjectType.SENSOR,
            valid_from=vf,
            properties={
                "metric": "LPS",
                "unit": "bool",
                "description": "Low pressure switch (< 7 bar alarm)",
                "health": "OK",
            },
            provenance=_prov("metropt_plc", raw_tag="PLC.APU01.LPS", record_id="TAG-LPS"),
        ),
        OntologyObject(
            object_id="sensor_oil_level",
            object_type=ObjectType.SENSOR,
            valid_from=vf,
            properties={
                "metric": "Oil_level",
                "unit": "bool",
                "description": "Low oil level switch",
                "health": "OK",
            },
            provenance=_prov(
                "metropt_plc",
                raw_tag="PLC.APU01.Oil_level",
                record_id="TAG-OIL-LVL",
            ),
        ),
        OntologyObject(
            object_id="sensor_dv_pressure",
            object_type=ObjectType.SENSOR,
            valid_from=vf,
            properties={
                "metric": "DV_pressure",
                "unit": "bar",
                "description": "Air dryer tower pressure drop",
                "health": "OK",
                "nominal_min": 0.0,
                "nominal_max": 1.5,
            },
            provenance=_prov(
                "metropt_plc",
                raw_tag="PLC.APU01.DV_pressure",
                record_id="TAG-DV-PRESS",
            ),
        ),
        # Spare Parts Inventory
        OntologyObject(
            object_id="part_dryer_valve_kit",
            object_type=ObjectType.SPARE_PART,
            valid_from=vf,
            properties={
                "name": "Air Dryer Solenoid & Valve Rebuild Kit",
                "sku": "APU-DV-KIT-01",
                "stock_qty": 2,
                "unit_cost_usd": 680.0,
                "lead_time_days": 5,
            },
            provenance=_prov("erp_inventory", record_id="SKU-DV-KIT-01"),
        ),
        OntologyObject(
            object_id="part_oil_seal_kit",
            object_type=ObjectType.SPARE_PART,
            valid_from=vf,
            properties={
                "name": "Screw Compressor Oil Seal & Filter Kit",
                "sku": "APU-OIL-SEAL-02",
                "stock_qty": 1,
                "unit_cost_usd": 920.0,
                "lead_time_days": 7,
            },
            provenance=_prov("erp_inventory", record_id="SKU-OIL-SEAL-02"),
        ),
        OntologyObject(
            object_id="part_lps_switch",
            object_type=ObjectType.SPARE_PART,
            valid_from=vf,
            properties={
                "name": "Low Pressure Switch Assembly (7 bar)",
                "sku": "APU-LPS-SW-03",
                "stock_qty": 3,
                "unit_cost_usd": 210.0,
                "lead_time_days": 3,
            },
            provenance=_prov("erp_inventory", record_id="SKU-LPS-SW-03"),
        ),
        # Technician Shifts
        OntologyObject(
            object_id="shift_day",
            object_type=ObjectType.TECHNICIAN_SHIFT,
            valid_from=vf,
            properties={
                "name": "Day Shift Maintenance Crew",
                "crew_available": 2,
                "shift_window": "06:00-18:00",
                "skills": ["pneumatic", "electrical", "plc"],
            },
            provenance=_prov("workforce_scheduler", record_id="SHIFT-DAY"),
        ),
        OntologyObject(
            object_id="shift_night",
            object_type=ObjectType.TECHNICIAN_SHIFT,
            valid_from=vf,
            properties={
                "name": "Night Shift Maintenance Crew",
                "crew_available": 1,
                "shift_window": "18:00-06:00",
                "skills": ["pneumatic", "electrical"],
            },
            provenance=_prov("workforce_scheduler", record_id="SHIFT-NIGHT"),
        ),
    ]

    link_specs: list[tuple[str, str, str, str]] = [
        # ISA-95 containment hierarchy
        ("lnk_plant_line", "CONTAINS", "plant_porto_depot", "line_tr04"),
        ("lnk_line_skid", "CONTAINS", "line_tr04", "skid_apu_01"),
        ("lnk_skid_apu_primary", "CONTAINS", "skid_apu_01", "apu_primary_01"),
        ("lnk_skid_apu_backup", "CONTAINS", "skid_apu_01", "apu_backup_01"),
        ("lnk_skid_motor", "CONTAINS", "skid_apu_01", "motor_apu_01"),
        ("lnk_skid_vfd", "CONTAINS", "skid_apu_01", "vfd_apu_01"),
        # Powertrain & redundancy
        ("lnk_vfd_motor", "DRIVES", "vfd_apu_01", "motor_apu_01"),
        ("lnk_motor_apu_primary", "DRIVES", "motor_apu_01", "apu_primary_01"),
        ("lnk_apu_redundancy", "REDUNDANT_WITH", "apu_primary_01", "apu_backup_01"),
        # Sensor instrumentation
        ("lnk_mon_tp2", "MONITORS", "sensor_tp2", "apu_primary_01"),
        ("lnk_mon_tp3", "MONITORS", "sensor_tp3", "apu_primary_01"),
        ("lnk_mon_oil_temp", "MONITORS", "sensor_oil_temp", "apu_primary_01"),
        ("lnk_mon_lps", "MONITORS", "sensor_lps", "apu_primary_01"),
        ("lnk_mon_oil_level", "MONITORS", "sensor_oil_level", "apu_primary_01"),
        ("lnk_mon_dv_pressure", "MONITORS", "sensor_dv_pressure", "apu_primary_01"),
        ("lnk_mon_motor_current", "MONITORS", "sensor_motor_current", "motor_apu_01"),
        # Spare parts & shift coverage
        ("lnk_apu_part_dv", "REQUIRES_PART", "apu_primary_01", "part_dryer_valve_kit"),
        ("lnk_apu_part_oil", "REQUIRES_PART", "apu_primary_01", "part_oil_seal_kit"),
        ("lnk_apu_part_lps", "REQUIRES_PART", "apu_primary_01", "part_lps_switch"),
        ("lnk_depot_part_dv", "STOCKS", "plant_porto_depot", "part_dryer_valve_kit"),
        ("lnk_depot_part_oil", "STOCKS", "plant_porto_depot", "part_oil_seal_kit"),
        ("lnk_depot_part_lps", "STOCKS", "plant_porto_depot", "part_lps_switch"),
        ("lnk_shift_day_skid", "MAINTAINS", "shift_day", "skid_apu_01"),
        ("lnk_shift_night_skid", "MAINTAINS", "shift_night", "skid_apu_01"),
        ("lnk_depot_shift_day", "SCHEDULES", "plant_porto_depot", "shift_day"),
        ("lnk_depot_shift_night", "SCHEDULES", "plant_porto_depot", "shift_night"),
    ]

    with store.lock:
        with store._transaction():
            for obj in objects:
                store.upsert_object(obj, as_of_tx=tx)
            for link_id, link_type, src, tgt in link_specs:
                store.upsert_link(
                    OntologyLink(
                        link_id=link_id,
                        link_type=link_type,
                        source_id=src,
                        target_id=tgt,
                        valid_from=vf,
                        provenance=_prov("isa95_seeder", record_id=link_id),
                    ),
                    as_of_tx=tx,
                )

    return {
        "plant": "plant_porto_depot",
        "line": "line_tr04",
        "skid": "skid_apu_01",
        "primary_compressor": "apu_primary_01",
        "backup_compressor": "apu_backup_01",
        "motor": "motor_apu_01",
        "vfd": "vfd_apu_01",
        "sensor_tp2": "sensor_tp2",
        "sensor_tp3": "sensor_tp3",
        "sensor_oil_temp": "sensor_oil_temp",
        "sensor_motor_current": "sensor_motor_current",
        "sensor_lps": "sensor_lps",
        "sensor_oil_level": "sensor_oil_level",
        "sensor_dv_pressure": "sensor_dv_pressure",
        "part_dryer_valve_kit": "part_dryer_valve_kit",
        "part_oil_seal_kit": "part_oil_seal_kit",
        "part_lps_switch": "part_lps_switch",
        "shift_day": "shift_day",
        "shift_night": "shift_night",
    }
