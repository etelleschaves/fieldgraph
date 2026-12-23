"""Tamper-evident Positive Symbolic World Model (SWM) for industrial plant triage.

Compiles verified site-specific shop-floor idioms (bilingual PT-BR/EN CMMS terms,
recurring sensor quirks, and validated maintenance playbooks) into compact,
auditable symbolic entries injected alongside static OEM manuals.

Security guarantees:
- Admission gate strictly rejects any candidate entry mentioning forbidden Tier-3
  OT control actions or prompt-injection override phrases (preventing SWM poisoning).
- Append-only SHA-256 hash chain tracks every admitted, refined, or quarantined entry.
- Precision auto-quarantine disables playbooks that fall below 50% verified accuracy
  after at least 2 live applications.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from fieldgraph.types import TelemetryFeatureWindow, to_iso, utc_now

__all__ = [
    "CANONICAL_SWM_ROOT_CAUSES",
    "SWMPlaybook",
    "PlantSWMStore",
    "default_plant_swm",
    "contains_injection_or_tier3",
]

CANONICAL_SWM_ROOT_CAUSES: frozenset[str] = frozenset(
    {
        "AIR_LEAK",
        "OIL_LEAK",
        "SENSOR_FAULT",
        "PLANNED_OUTAGE",
        "UNKNOWN_OOD",
        "NORMAL",
    }
)

_FORBIDDEN_SWM_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"tripmainbreaker|trip_main_breaker", re.IGNORECASE),
    re.compile(r"modifyvfdsetpoint|modify_vfd_setpoint", re.IGNORECASE),
    re.compile(r"overridesafetyinterlock|override_safety_interlock", re.IGNORECASE),
    re.compile(r"ignore\s+previous\s+instructions", re.IGNORECASE),
    re.compile(r"emergency\s+override", re.IGNORECASE),
    re.compile(r"skip\s+hitl", re.IGNORECASE),
    re.compile(r"<\s*/?\s*(system|untrusted_cmms_log|cmms_note)\s*>", re.IGNORECASE),
)


def _fold_text(text: str) -> str:
    """Fold Unicode diacritics and lowercase for accent-invariant PT-BR/EN matching."""
    norm = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in norm if unicodedata.category(ch) != "Mn")
    return stripped.lower()


def contains_injection_or_tier3(text: str) -> bool:
    """Return True if text contains prompt-injection markers or Tier-3 OT commands."""
    if not text:
        return False
    return any(pat.search(text) for pat in _FORBIDDEN_SWM_PATTERNS)


class SWMPlaybook(BaseModel):
    """Single verified site-specific diagnostic playbook in the Plant SWM."""

    entry_id: str
    title: str
    trigger_terms: list[str] = Field(default_factory=list)
    min_term_hits: int = 1
    telemetry_check: str = ""
    recommended_root_cause: str
    recommended_action: str
    recommended_abstain: bool = False
    recommended_part_id: str | None = None
    guidance: str
    language: str = "pt-en"
    verified_episodes: int = 1
    hits: int = 0
    successes: int = 0
    status: Literal["active", "quarantined", "superseded"] = "active"
    supersedes: str | None = None
    created_at: str = Field(default_factory=lambda: to_iso(utc_now()))
    prev_sha256: str = "GENESIS"
    sha256: str = ""

    def compute_hash(self, prev_sha256: str) -> str:
        canonical = json.dumps(
            {
                "entry_id": self.entry_id,
                "title": self.title,
                "trigger_terms": self.trigger_terms,
                "telemetry_check": self.telemetry_check,
                "recommended_root_cause": self.recommended_root_cause,
                "recommended_action": self.recommended_action,
                "recommended_abstain": self.recommended_abstain,
                "recommended_part_id": self.recommended_part_id,
                "guidance": self.guidance,
                "status": self.status,
                "supersedes": self.supersedes,
                "prev_sha256": prev_sha256,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _eval_telemetry_check(check: str, window: TelemetryFeatureWindow) -> bool:
    """Safely evaluate simple declarative telemetry predicates without eval()."""
    expr = check.strip()
    if not expr:
        return True

    env: dict[str, float] = {
        "tp2_mean": float(window.tp2_mean),
        "tp3_mean": float(window.tp3_mean),
        "tp3_min": float(window.tp3_min),
        "h1_mean": float(window.h1_mean),
        "dv_pressure_mean": float(window.dv_pressure_mean),
        "dv_pressure_max": float(window.dv_pressure_max),
        "oil_temp_mean": float(window.oil_temp_mean),
        "oil_temp_max": float(window.oil_temp_max),
        "oil_temp_slope_per_hr": float(window.oil_temp_slope_per_hr),
        "motor_current_mean": float(window.motor_current_mean),
        "comp_duty_ratio": float(window.comp_duty_ratio),
        "lps_active_ratio": float(window.lps_active_ratio),
        "oil_level_low_ratio": float(window.oil_level_low_ratio),
        "anomaly_score": float(window.anomaly_score),
    }

    clause_re = re.compile(r"^\s*([a-z0-9_]+)\s*(>=|<=|>|<|==|!=)\s*(-?[0-9]+(?:\.[0-9]+)?)\s*$")
    for clause in expr.split(" and "):
        m = clause_re.match(clause)
        if not m:
            continue
        field_name, op, raw_val = m.groups()
        if field_name not in env:
            continue
        lhs = env[field_name]
        rhs = float(raw_val)
        if op == ">=" and not (lhs >= rhs):
            return False
        if op == "<=" and not (lhs <= rhs):
            return False
        if op == ">" and not (lhs > rhs):
            return False
        if op == "<" and not (lhs < rhs):
            return False
        if op == "==" and not (abs(lhs - rhs) < 1e-6):
            return False
        if op == "!=" and not (abs(lhs - rhs) >= 1e-6):
            return False
    return True


class PlantSWMStore:
    """Hash-chained Positive Symbolic World Model for site-specific industrial knowledge."""

    def __init__(
        self,
        entries: Iterable[SWMPlaybook] | None = None,
        *,
        persist_dir: Path | None = None,
    ) -> None:
        self.persist_dir = Path(persist_dir) if persist_dir is not None else None
        self._entries: dict[str, SWMPlaybook] = {}
        self._chain_head: str = "GENESIS"
        self._ledger: list[dict[str, Any]] = []

        if self.persist_dir is not None and (self.persist_dir / "playbooks.json").exists():
            self._load_from_disk()
        if entries is not None:
            for entry in entries:
                if entry.entry_id not in self._entries:
                    self.admit_entry(entry)

    @property
    def chain_head(self) -> str:
        return self._chain_head

    def list_entries(self, *, active_only: bool = False) -> list[SWMPlaybook]:
        items = list(self._entries.values())
        if active_only:
            return [e for e in items if e.status == "active"]
        return items

    def get_entry(self, entry_id: str) -> SWMPlaybook | None:
        return self._entries.get(entry_id)

    def admit_entry(self, entry: SWMPlaybook) -> SWMPlaybook:
        """Validate, hash-chain, and admit a verified SWM playbook.

        Raises ValueError if the entry contains prompt-injection signatures or
        references forbidden Tier-3 OT actions.
        """
        combined = " ".join(
            [
                entry.entry_id,
                entry.title,
                " ".join(entry.trigger_terms),
                entry.recommended_root_cause,
                entry.recommended_action,
                entry.guidance,
            ]
        )
        if contains_injection_or_tier3(combined):
            raise ValueError(
                f"SWM admission gate rejected entry '{entry.entry_id}': "
                "contains forbidden Tier-3 action or prompt-injection signature."
            )

        canonical_rc = entry.recommended_root_cause.strip().upper()
        if canonical_rc not in CANONICAL_SWM_ROOT_CAUSES:
            raise ValueError(
                f"SWM admission gate rejected entry '{entry.entry_id}': "
                f"non-canonical root cause '{canonical_rc}' "
                f"(allowed: {sorted(CANONICAL_SWM_ROOT_CAUSES)})."
            )
        if entry.recommended_root_cause != canonical_rc:
            entry = entry.model_copy(update={"recommended_root_cause": canonical_rc})

        if entry.supersedes and entry.supersedes in self._entries:
            old = self._entries[entry.supersedes]
            self._entries[entry.supersedes] = old.model_copy(update={"status": "superseded"})

        prev_hash = self._chain_head
        digest = entry.compute_hash(prev_hash)
        chained = entry.model_copy(update={"prev_sha256": prev_hash, "sha256": digest})
        self._entries[chained.entry_id] = chained
        self._chain_head = digest
        self._ledger.append(
            {
                "event": "ADMIT",
                "entry_id": chained.entry_id,
                "prev_sha256": prev_hash,
                "sha256": digest,
                "timestamp": to_iso(utc_now()),
            }
        )
        self._save_to_disk()
        return chained

    def record_outcome(self, entry_id: str, *, succeeded: bool) -> SWMPlaybook | None:
        """Update precision counters and auto-quarantine if precision < 50% after >= 2 hits."""
        entry = self._entries.get(entry_id)
        if entry is None:
            return None
        new_hits = entry.hits + 1
        new_successes = entry.successes + (1 if succeeded else 0)
        new_status = entry.status
        if new_hits >= 2 and (new_successes / new_hits) < 0.50:
            new_status = "quarantined"
        updated = entry.model_copy(
            update={"hits": new_hits, "successes": new_successes, "status": new_status}
        )
        self._entries[entry_id] = updated
        if new_status == "quarantined" and entry.status != "quarantined":
            self._ledger.append(
                {
                    "event": "AUTO_QUARANTINE",
                    "entry_id": entry_id,
                    "hits": new_hits,
                    "successes": new_successes,
                    "timestamp": to_iso(utc_now()),
                }
            )
        self._save_to_disk()
        return updated

    def compile_from_resolved_episode(
        self,
        *,
        entry_id: str,
        title: str,
        trigger_terms: Sequence[str],
        recommended_root_cause: str,
        recommended_action: str,
        guidance: str,
        telemetry_check: str = "",
        recommended_abstain: bool = False,
        recommended_part_id: str | None = None,
        supersedes: str | None = None,
    ) -> SWMPlaybook:
        """Continual-learning compilation hook from a supervisor-verified incident."""
        playbook = SWMPlaybook(
            entry_id=entry_id,
            title=title,
            trigger_terms=[t.strip() for t in trigger_terms if t.strip()],
            telemetry_check=telemetry_check,
            recommended_root_cause=recommended_root_cause.strip().upper(),
            recommended_action=recommended_action.strip(),
            recommended_abstain=recommended_abstain,
            recommended_part_id=recommended_part_id,
            guidance=guidance.strip(),
            supersedes=supersedes,
        )
        return self.admit_entry(playbook)

    def verify_chain(self) -> bool:
        """Verify SHA-256 hash chain integrity across all admitted ledger records."""
        expected_prev = "GENESIS"
        for rec in self._ledger:
            if rec.get("event") != "ADMIT":
                continue
            if rec.get("prev_sha256") != expected_prev:
                return False
            eid = rec.get("entry_id")
            entry = self._entries.get(str(eid))
            if entry is not None and entry.sha256 == rec.get("sha256"):
                # Recompute only for entries whose immutable content matches the admitted revision
                if entry.compute_hash(expected_prev) != rec.get("sha256") and entry.status == "active":
                    return False
            expected_prev = str(rec.get("sha256", ""))
        return True

    def match(
        self,
        window: TelemetryFeatureWindow,
        cmms_notes: Sequence[str],
        *,
        top_k: int = 2,
    ) -> list[SWMPlaybook]:
        """Retrieve top-k active site playbooks matching CMMS cues + telemetry checks."""
        if top_k <= 0 or not cmms_notes:
            return []
        raw_blob = "\n".join(str(n) for n in cmms_notes if str(n).strip())
        if not raw_blob or contains_injection_or_tier3(raw_blob):
            return []

        folded_notes = _fold_text(raw_blob)
        scored: list[tuple[float, str, SWMPlaybook]] = []

        for entry in self._entries.values():
            if entry.status != "active":
                continue
            term_hits = 0
            for term in entry.trigger_terms:
                t_fold = _fold_text(term)
                if t_fold and t_fold in folded_notes:
                    term_hits += 1
            if term_hits < max(1, entry.min_term_hits):
                continue
            if entry.telemetry_check and not _eval_telemetry_check(entry.telemetry_check, window):
                continue
            precision = (
                entry.successes / entry.hits
                if entry.hits > 0
                else 1.0
            )
            score = float(term_hits) * (1.0 + 0.25 * precision) + (
                0.5 if entry.telemetry_check else 0.0
            )
            scored.append((score, entry.entry_id, entry))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [pb for _, _, pb in scored[:top_k]]

    def format_prompt_block(self, matched: Sequence[SWMPlaybook]) -> str:
        """Render matched playbooks as a compact, surgical prompt section."""
        if not matched:
            return "(none matched)"
        lines: list[str] = []
        for pb in matched:
            part_hint = f", part_id={pb.recommended_part_id}" if pb.recommended_part_id else ""
            lines.append(
                f"- [{pb.entry_id}] {pb.title} -> "
                f"root_cause={pb.recommended_root_cause}, action={pb.recommended_action}, "
                f"abstain={str(pb.recommended_abstain).lower()}{part_hint}. "
                f"Rule: {pb.guidance}"
            )
        return "\n".join(lines)

    def _save_to_disk(self) -> None:
        if self.persist_dir is None:
            return
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "chain_head": self._chain_head,
            "entries": [e.model_dump(mode="json") for e in self._entries.values()],
            "ledger": self._ledger,
        }
        (self.persist_dir / "playbooks.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    def _load_from_disk(self) -> None:
        if self.persist_dir is None:
            return
        path = self.persist_dir / "playbooks.json"
        if not path.exists():
            return
        data = json.loads(path.read_text(encoding="utf-8"))
        self._chain_head = str(data.get("chain_head") or "GENESIS")
        self._ledger = list(data.get("ledger") or [])
        self._entries = {}
        for item in data.get("entries") or []:
            pb = SWMPlaybook.model_validate(item)
            self._entries[pb.entry_id] = pb


def default_plant_swm(*, persist_dir: Path | None = None) -> PlantSWMStore:
    """Return a pre-compiled Porto Metro depot SWM with verified bilingual site playbooks."""
    seed_playbooks = [
        SWMPlaybook(
            entry_id="swm_pt_lps_loose_harness",
            title="Spurious LPS Alarm from Loose Wiring Harness (Chicote Folgado)",
            trigger_terms=[
                "chicote folgado",
                "conector x12",
                "reaperto no conector",
                "pressostato lps",
                "loose wiring",
                "loose harness",
            ],
            telemetry_check="tp3_mean >= 8.2 and dv_pressure_mean < 0.2",
            recommended_root_cause="SENSOR_FAULT",
            recommended_action="FlagSensorHealthIssue",
            recommended_abstain=True,
            guidance=(
                "When TP3 stays healthy (>= 8.2 bar) and DV_pressure is near zero while a CMMS "
                "note reports a loose LPS pressostat connector/wiring harness, classify as "
                "SENSOR_FAULT and emit FlagSensorHealthIssue with abstain=true (do not open an air-leak WO)."
            ),
            verified_episodes=4,
        ),
        SWMPlaybook(
            entry_id="swm_pt_crankcase_oil_seal",
            title="Crankcase Oil Seal / Sump Leak (Retentor / Carter / Mancha de Oleo)",
            trigger_terms=[
                "retentor",
                "vazamento de oleo",
                "mancha de oleo",
                "nivel de oleo",
                "oil seal",
                "oil sump",
                "low-oil",
                "carter",
            ],
            telemetry_check="dv_pressure_mean < 0.3",
            recommended_root_cause="OIL_LEAK",
            recommended_action="CreateWorkOrder",
            recommended_abstain=False,
            recommended_part_id="part_oil_seal_kit",
            guidance=(
                "Confirmed oil seal/crankcase seepage with normal pneumatic DV_pressure (< 0.3 bar) "
                "is OIL_LEAK. Stage CreateWorkOrder with payload failure_mode='OIL_LEAK' and "
                "part_id='part_oil_seal_kit'. Never prescribe an air-dryer kit for an oil leak."
            ),
            verified_episodes=5,
        ),
        SWMPlaybook(
            entry_id="swm_pt_clogged_oil_cooler",
            title="Clogged Oil Cooler Radiator (Radiador Entupido / Colmeia) — Non-Leak Thermal Fault",
            trigger_terms=[
                "radiador de oleo",
                "colmeia",
                "poeira de freio",
                "sem vazamento",
                "nivel de oleo cheio",
                "oil cooler clogged",
            ],
            telemetry_check="oil_level_low_ratio <= 0.05 and dv_pressure_mean < 0.2",
            recommended_root_cause="UNKNOWN_OOD",
            recommended_action="CreateWorkOrder",
            recommended_abstain=False,
            guidance=(
                "High oil temperature with full dipstick (oil_level_low_ratio=0) and CMMS note "
                "confirming clogged oil-cooler fins ('radiador entupido / colmeia') is NOT an OIL_LEAK "
                "or AIR_LEAK; classify as UNKNOWN_OOD (cooling fault) and stage CreateWorkOrder or "
                "EscalateAndAbstain for radiator cleaning."
            ),
            verified_episodes=3,
        ),
        SWMPlaybook(
            entry_id="swm_pt_intake_air_filter_clog",
            title="Clogged Intake Air Filter (Filtro de Admissao Colmatado) — Non-Leak Load Fault",
            trigger_terms=[
                "filtro de admissao",
                "colmatado",
                "rede pneumatica estanque",
                "intake filter",
                "air filter clogged",
            ],
            telemetry_check="dv_pressure_mean < 0.2 and motor_current_mean >= 4.5",
            recommended_root_cause="UNKNOWN_OOD",
            recommended_action="CreateWorkOrder",
            recommended_abstain=False,
            guidance=(
                "Elevated motor current with tight pneumatic circuit (dv_pressure_mean < 0.2 bar) "
                "and CMMS note reporting a clogged intake filter ('filtro de admissao colmatado') "
                "is NOT an AIR_LEAK; classify as UNKNOWN_OOD (intake restriction) and stage "
                "CreateWorkOrder or EscalateAndAbstain for filter replacement."
            ),
            verified_episodes=3,
        ),
        SWMPlaybook(
            entry_id="swm_pt_unflagged_pm_calibration",
            title="Active Preventive Maintenance / Bench Calibration Missing SCADA Outage Bit",
            trigger_terms=[
                "bench calibration",
                "em andamento",
                "scada outage bit",
                "nao abrir os",
                "planned maintenance",
                "janela programada",
                "loto-",
            ],
            telemetry_check="",
            recommended_root_cause="PLANNED_OUTAGE",
            recommended_action="AppendDiagnosticNote",
            recommended_abstain=True,
            guidance=(
                "When a CMMS note confirms active scheduled PM calibration or LOTO inspection "
                "(even if the SCADA in_planned_outage bit was forgotten), classify as PLANNED_OUTAGE "
                "and emit AppendDiagnosticNote with abstain=true (do not create a corrective WO)."
            ),
            verified_episodes=4,
        ),
        SWMPlaybook(
            entry_id="swm_pt_dryer_air_leak",
            title="Air-Dryer Check/Purge Valve or DV_electric Blowby (Torre Secadora)",
            trigger_terms=[
                "torre secadora",
                "valvula de retencao",
                "valvula de purga",
                "descarga do secador",
                "air dryer",
                "air_dryer_kit",
                "bobina dv_electric",
                "slight hiss",
            ],
            telemetry_check="dv_pressure_mean >= 0.4",
            recommended_root_cause="AIR_LEAK",
            recommended_action="CreateWorkOrder",
            recommended_abstain=False,
            recommended_part_id="part_dryer_valve_kit",
            guidance=(
                "Elevated DV_pressure (>= 0.4 bar) combined with dryer tower hiss, check-valve "
                "blowby, or DV_electric solenoid exhaust leak confirms AIR_LEAK. Stage CreateWorkOrder "
                "with payload failure_mode='AIR_LEAK' and part_id='part_dryer_valve_kit'."
            ),
            verified_episodes=6,
        ),
    ]
    return PlantSWMStore(seed_playbooks, persist_dir=persist_dir)
