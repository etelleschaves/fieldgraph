"""Industrial reliability manuals, bilingual CMMS glossary, and accent-aware BM25 retriever.

Provides a deterministic, zero-external-dependency corpus of 20 engineering
troubleshooting sections grounded in ISO 14224, ISO 20816-3, railway Air
Production Unit (APU) MetroPT compressor physics, PT-BR/EN industrial CMMS
terminology, and spare-parts lead-time references.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator
from typing import Final

from pydantic import BaseModel, Field

from fieldgraph.types import EvidenceCitation

__all__ = ["ManualSection", "ManualCorpus", "default_manual_corpus"]

_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"[a-z0-9]+")

# Common English and Portuguese function words excluded so bilingual IDF isn't
# skewed by prepositions/articles that only occur in PT-BR glossary sections.
# Single letters a/b/c/d are intentionally kept for ISO 20816-3 Zone A-D queries.
_STOPWORDS: Final[frozenset[str]] = frozenset(
    {
        # English
        "the",
        "and",
        "or",
        "of",
        "to",
        "in",
        "on",
        "at",
        "by",
        "for",
        "with",
        "from",
        "as",
        "an",
        "is",
        "are",
        "was",
        "were",
        "be",
        "that",
        "this",
        "it",
        # Portuguese
        "de",
        "da",
        "do",
        "das",
        "dos",
        "no",
        "na",
        "nos",
        "nas",
        "em",
        "com",
        "para",
        "por",
        "ou",
        "ao",
        "aos",
        "um",
        "uma",
        "os",
        "as",
        "e",
        "o",
    }
)

# Per-field BM25F weights and length-normalization parameters.
_FIELD_WEIGHTS: Final[dict[str, float]] = {
    "section_id": 3.2,
    "standard_ref": 2.4,
    "title": 2.6,
    "tags": 2.2,
    "text": 1.0,
}
_FIELD_B: Final[dict[str, float]] = {
    "section_id": 0.3,
    "standard_ref": 0.4,
    "title": 0.5,
    "tags": 0.5,
    "text": 0.75,
}
_BM25_K1: Final[float] = 1.5
_EXCERPT_MAX_CHARS: Final[int] = 240


def _fold_accents(text: str) -> str:
    """Fold diacritics (e.g. ó->o, ç->c, ã->a) using Unicode NFKD normalization."""
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")


def _normalize_token(token: str) -> str:
    """Apply lightweight, deterministic EN/PT plural folding without corrupting acronyms."""
    if len(token) < 4:
        return token
    if token.endswith("ais") and len(token) >= 6:
        # Portuguese -al plurals: mancais -> mancal, terminais -> terminal
        return token[:-3] + "al"
    if token.endswith(("ores", "ares", "ires")) and len(token) >= 6:
        # Portuguese -or/-ar/-ir plurals: retentores -> retentor, sensores -> sensor, secadores -> secador
        return token[:-2]
    if token.endswith(("ches", "shes", "xes")) and len(token) >= 5:
        # English sibilant plurals: switches -> switch
        return token[:-2]
    if token.endswith("s") and not token.endswith(("ss", "us", "is", "ms")):
        return token[:-1]
    return token


def _tokenize(text: str) -> list[str]:
    """Fold accents, lowercase, split into alphanumeric tokens, drop stopwords, and normalize."""
    folded = _fold_accents(text).lower()
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(folded):
        if raw in _STOPWORDS:
            continue
        tokens.append(_normalize_token(raw))
    return tokens


class ManualSection(BaseModel):
    """A grounded industrial manual, standard, or bilingual glossary section."""

    section_id: str
    manual_id: str
    title: str
    standard_ref: str
    language: str = "en"  # "en" or "pt-en"
    text: str
    tags: list[str] = Field(default_factory=list)


class _IndexedDoc:
    __slots__ = ("section", "field_tfs", "field_lens", "terms")

    def __init__(self, section: ManualSection) -> None:
        self.section = section
        raw_fields = {
            "section_id": _tokenize(section.section_id),
            "standard_ref": _tokenize(section.standard_ref),
            "title": _tokenize(section.title),
            "tags": _tokenize(" ".join(section.tags)),
            "text": _tokenize(section.text),
        }
        self.field_tfs: dict[str, Counter[str]] = {
            name: Counter(tokens) for name, tokens in raw_fields.items()
        }
        self.field_lens: dict[str, int] = {
            name: len(tokens) for name, tokens in raw_fields.items()
        }
        all_terms: set[str] = set()
        for tf in self.field_tfs.values():
            all_terms.update(tf.keys())
        self.terms: frozenset[str] = frozenset(all_terms)


class ManualCorpus:
    """In-memory industrial manual corpus with deterministic accent-aware BM25 search."""

    def __init__(self, sections: Iterable[ManualSection]) -> None:
        section_list = list(sections)
        by_id: dict[str, ManualSection] = {}
        for sec in section_list:
            if sec.section_id in by_id:
                raise ValueError(f"Duplicate manual section_id: {sec.section_id!r}")
            by_id[sec.section_id] = sec

        self._sections: tuple[ManualSection, ...] = tuple(section_list)
        self._by_id: dict[str, ManualSection] = by_id
        self._docs: tuple[_IndexedDoc, ...] = tuple(_IndexedDoc(s) for s in self._sections)

        n_docs = len(self._docs)
        self._avg_field_lens: dict[str, float] = {}
        for field_name in _FIELD_WEIGHTS:
            if n_docs == 0:
                self._avg_field_lens[field_name] = 1.0
            else:
                avg = sum(doc.field_lens[field_name] for doc in self._docs) / n_docs
                self._avg_field_lens[field_name] = avg if avg > 0.0 else 1.0

        doc_freq: Counter[str] = Counter()
        for doc in self._docs:
            for term in doc.terms:
                doc_freq[term] += 1

        # Lucene-style non-negative BM25 IDF: ln(1 + (N - df + 0.5) / (df + 0.5))
        self._idf: dict[str, float] = {
            term: math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for term, df in doc_freq.items()
        }

    def __len__(self) -> int:
        return len(self._sections)

    def __iter__(self) -> Iterator[ManualSection]:
        return iter(self._sections)

    @property
    def sections(self) -> tuple[ManualSection, ...]:
        return self._sections

    def get_section(self, section_id: str) -> ManualSection | None:
        """Return a manual section by exact section_id, or None if not found."""
        return self._by_id.get(section_id)

    def valid_section_ids(self) -> set[str]:
        """Return the set of all valid section_ids in the corpus."""
        return set(self._by_id.keys())

    def search(self, query: str, top_k: int = 3) -> list[ManualSection]:
        """Search the corpus using deterministic accent-aware BM25F."""
        if top_k <= 0 or not self._docs:
            return []
        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        query_tf = Counter(query_tokens)
        scored: list[tuple[float, str, ManualSection]] = []

        for doc in self._docs:
            score = 0.0
            for term, q_count in query_tf.items():
                idf = self._idf.get(term)
                if idf is None:
                    continue
                weighted_tf = 0.0
                for field_name, weight in _FIELD_WEIGHTS.items():
                    tf = doc.field_tfs[field_name].get(term, 0)
                    if tf == 0:
                        continue
                    b = _FIELD_B[field_name]
                    dl = doc.field_lens[field_name]
                    avgdl = self._avg_field_lens[field_name]
                    denom = (1.0 - b) + b * (dl / avgdl)
                    weighted_tf += weight * (tf / denom)
                if weighted_tf > 0.0:
                    tf_norm = (weighted_tf * (_BM25_K1 + 1.0)) / (weighted_tf + _BM25_K1)
                    # Mild boost for repeated query terms without letting spam dominate
                    q_weight = 1.0 + math.log(q_count)
                    score += idf * tf_norm * q_weight
            if score > 0.0:
                scored.append((score, doc.section.section_id, doc.section))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [sec for _, _, sec in scored[:top_k]]

    @staticmethod
    def to_citation(section: ManualSection) -> EvidenceCitation:
        """Convert a ManualSection into a canonical EvidenceCitation."""
        body = " ".join(section.text.split())
        prefix = f"[{section.standard_ref}] {section.title}: "
        budget = max(40, _EXCERPT_MAX_CHARS - len(prefix))
        if len(body) > budget:
            snippet = body[: budget - 1].rstrip(" ,;:-") + "…"
        else:
            snippet = body
        return EvidenceCitation(
            source_type="manual_section",
            ref_id=section.section_id,
            excerpt=f"{prefix}{snippet}",
        )


def _build_default_sections() -> list[ManualSection]:
    """Return the 20 grounded industrial manual and bilingual glossary sections."""
    return [
        # ------------------------------------------------------------------
        # ISO 14224 Failure Taxonomy (5 sections)
        # ------------------------------------------------------------------
        ManualSection(
            section_id="ISO-14224-AIR",
            manual_id="ISO-14224",
            title="ISO 14224 Failure Taxonomy: Air & Pneumatic Leakage (ELU/ILU)",
            standard_ref="ISO 14224:2016 Annex B (ELU/ILU)",
            language="en",
            text=(
                "Classifies external utility-medium leakage (ELU) and internal leakage (ILU) across "
                "compressed-air generation, twin-tower air dryers, check valves, pneumatic hoses, "
                "and main reservoirs. Primary symptoms include inability to maintain downstream "
                "panel pressure (TP3 decaying below nominal), elevated DV_pressure during load, "
                "elevated compressor COMP continuous duty cycle, uninterrupted dryer purge flow, "
                "and secondary Oil_temperature rise due to prolonged compression. Verify leak "
                "isolation using ultrasonic detection or soap-bubble inspection across dryer "
                "manifolds, fittings, and discharge valves before condemning the compressor head."
            ),
            tags=[
                "iso-14224",
                "air-leak",
                "pneumatic",
                "elu",
                "ilu",
                "dryer",
                "reservoir",
                "leakage",
                "tp3",
                "dv_pressure",
                "comp",
                "taxonomy",
            ],
        ),
        ManualSection(
            section_id="ISO-14224-OIL",
            manual_id="ISO-14224",
            title="ISO 14224 Failure Taxonomy: Oil Leakage & Lubrication Degradation",
            standard_ref="ISO 14224:2016 Annex B (Lubrication/ELU)",
            language="en",
            text=(
                "Covers external lubricant leakage at shaft oil seals, sump gaskets, and cooler "
                "fittings as well as internal oil degradation, viscosity loss, and oil starvation. "
                "Lubrication faults manifest as low oil-level switch activation and rapid bearing "
                "or sump oil temperature climb ahead of mechanical seizure. Under ISO 14224 root-"
                "cause coding, distinguish mechanical seal failure (wear/aging) from overpressure "
                "blow-by. Immediate containment and oil-seal inspection are required because "
                "running under lubricant starvation causes irreversible rotor and bearing damage."
            ),
            tags=[
                "iso-14224",
                "oil-leak",
                "lubrication",
                "oil-seal",
                "thermal-runaway",
                "sump",
                "starvation",
                "taxonomy",
            ],
        ),
        ManualSection(
            section_id="ISO-14224-ELP",
            manual_id="ISO-14224",
            title="ISO 14224 Failure Taxonomy: Electrical Power & Motor Overload (ELP)",
            standard_ref="ISO 14224:2016 Annex B (Electrical/OHE)",
            language="en",
            text=(
                "Covers electrical supply anomalies, phase unbalance, contactor wear, VFD drive "
                "faults, winding insulation breakdown, and sustained motor current overload. "
                "Distinguish transient cut-in inrush current from steady-state overcurrent caused "
                "by mechanical drag, seized bearings, or unloader valve failure. Record motor "
                "phase current, insulation resistance (megger), and winding temperature when "
                "classifying electrical power failures versus driven-equipment mechanical faults."
            ),
            tags=[
                "iso-14224",
                "electrical",
                "elp",
                "motor-overload",
                "overcurrent",
                "vfd",
                "contactor",
                "winding",
                "taxonomy",
            ],
        ),
        ManualSection(
            section_id="ISO-14224-INS",
            manual_id="ISO-14224",
            title="ISO 14224 Failure Taxonomy: Instrumentation & Sensor Fault vs. Physical Failure",
            standard_ref="ISO 14224:2016 Annex B (Instrumentation/ERO)",
            language="en",
            text=(
                "Explicitly separates instrumentation, control-loop, and sensor faults (INS) from "
                "true physical equipment degradation. Typical INS failure mechanisms include loose "
                "pressure-switch wiring harnesses, corroded connector pins, drifted analog "
                "transducers, frozen PLC registers, and flatlined ADC channels showing zero "
                "variance. Always cross-check a discrete alarm (such as LPS) against independent "
                "analog process transmitters (TP2, TP3, Reservoirs) and recent maintenance notes "
                "before dispatching mechanical overhaul crews or replacing major pneumatic hardware."
            ),
            tags=[
                "iso-14224",
                "ins",
                "instrumentation",
                "sensor-fault",
                "false-alarm",
                "wiring-harness",
                "flatlined",
                "transducer",
                "plc",
                "taxonomy",
            ],
        ),
        ManualSection(
            section_id="ISO-14224-VIB",
            manual_id="ISO-14224",
            title="ISO 14224 Failure Taxonomy: Mechanical & Bearing Vibration (VIB)",
            standard_ref="ISO 14224:2016 Annex B (VIB/Mechanical)",
            language="en",
            text=(
                "Classifies excessive vibration, rolling-element bearing spalling, rotor unbalance, "
                "shaft misalignment, soft-foot structural looseness, and coupling wear on electric "
                "motors and rotary compressors. Diagnose drive-end (DE) and non-drive-end (NDE) "
                "bearings via broadband RMS velocity trending and FFT harmonic peaks (1X unbalance, "
                "2X misalignment, BPFO/BPFI bearing raceway defects). Pair vibration measurements "
                "with ISO 20816-3 zone limits and oil temperature trends to prioritize alignment, "
                "shimming, or bearing replacement."
            ),
            tags=[
                "iso-14224",
                "vib",
                "vibration",
                "bearing",
                "misalignment",
                "unbalance",
                "mechanical",
                "coupling",
                "taxonomy",
            ],
        ),
        # ------------------------------------------------------------------
        # ISO 20816-3 Vibration Severity Zones (1 section)
        # ------------------------------------------------------------------
        ManualSection(
            section_id="ISO-20816-3",
            manual_id="ISO-20816",
            title="ISO 20816-3 Vibration Severity Zones for Group 2 Medium Motors (15–300 kW)",
            standard_ref="ISO 20816-3:2022 Group 2 (15 kW–300 kW)",
            language="en",
            text=(
                "Broadband vibration RMS velocity severity thresholds (10 Hz to 1000 Hz, mm/s) for "
                "ISO 20816-3 Group 2 medium industrial electric motors and compressors rated "
                "15 kW to 300 kW (>600 rpm). Rigid foundation limits: Zone A (newly commissioned "
                "good) <= 1.4 mm/s; Zone B (unrestricted long-term operation) > 1.4 to 2.8 mm/s; "
                "Zone C (restricted short-term operation, alarm, schedule corrective maintenance) "
                "> 2.8 to 4.5 mm/s; Zone D (severe damage imminent, trip/stop required) > 4.5 mm/s. "
                "Flexible foundation limits: Zone A <= 2.3 mm/s; Zone B > 2.3 to 4.5 mm/s; "
                "Zone C > 4.5 to 7.1 mm/s; Zone D > 7.1 mm/s. Escalate to alignment and bearing "
                "inspection whenever vibration enters Zone C or rises > 25% above baseline."
            ),
            tags=[
                "iso-20816-3",
                "vibration",
                "rms",
                "velocity",
                "mm/s",
                "zone-a",
                "zone-b",
                "zone-c",
                "zone-d",
                "group-2",
                "15kw-300kw",
                "motor",
            ],
        ),
        # ------------------------------------------------------------------
        # Railway APU Air-Compressor Fault Trees (8 sections)
        # ------------------------------------------------------------------
        ManualSection(
            section_id="APU-3.1",
            manual_id="APU-OEM-MANUAL",
            title="Railway APU Pneumatic Circuit & MetroPT Sensor Architecture",
            standard_ref="APU-OEM-REV4 §3.1",
            language="en",
            text=(
                "The railway Air Production Unit (APU) feeds brake and suspension air via an "
                "electric motor-driven compressor, oil separator, twin-tower desiccant air dryer "
                "(H1), and main storage tanks (Reservoirs). Key telemetry channels: TP2 measures "
                "compressor discharge pressure (bar, ~8–10 bar loaded, ~0 bar unloaded); TP3 "
                "measures pneumatic panel pressure (bar, nominal 8.3–10.2 bar); H1 tracks air-dryer "
                "separator purge pressure drop; DV_pressure measures tower discharge valve drop "
                "(normally ~0 bar while loading and active during regeneration); Reservoirs tracks "
                "downstream storage pressure closely matching TP3; COMP indicates intake unloader "
                "state (0 = loaded/compressing, 1 = unloaded/idle); DV_eletric (DV_electric) "
                "commands the dryer solenoid; LPS is the binary Low-Pressure Switch (< 7 bar trip); "
                "Oil_temperature and Oil_level monitor compressor sump health; Motor_current tracks "
                "three-phase drive load (A)."
            ),
            tags=[
                "apu",
                "pneumatic-circuit",
                "metropt",
                "tp2",
                "tp3",
                "h1",
                "dv_pressure",
                "reservoirs",
                "comp",
                "dv_eletric",
                "dv_electric",
                "lps",
                "oil_temperature",
                "oil_level",
                "motor_current",
            ],
        ),
        ManualSection(
            section_id="APU-4.1",
            manual_id="APU-OEM-MANUAL",
            title="Air-Dryer & Pneumatic Circuit Leak Fault Tree",
            standard_ref="APU-OEM-REV4 §4.1",
            language="en",
            text=(
                "Signature of a true pneumatic or air-dryer leak (vazamento pneumático / secador de "
                "ar) in the railway APU: DV_pressure remains abnormally elevated during compressor "
                "loading (> 1.0–2.0 bar instead of near 0 bar), TP3 pneumatic panel pressure decays "
                "below 8.2 bar despite sustained compression, COMP stays locked in high continuous "
                "load duty ratio, Oil_temperature climbs progressively above 70 °C from "
                "uninterrupted pumping, and persistent pressure loss eventually triggers the LPS "
                "low-pressure switch (< 7.0 bar). Cross-reference ISO-14224-AIR. Recommended "
                "action: schedule air-dryer tower and pneumatic circuit leak inspection, reserve an "
                "air-dryer desiccant/valve kit (PARTS-01), and evaluate switching to the redundant "
                "APU if TP3 continues falling."
            ),
            tags=[
                "apu",
                "air-leak",
                "air-dryer",
                "secador-de-ar",
                "vazamento-pneumatico",
                "dv_pressure",
                "tp3",
                "comp",
                "oil_temperature",
                "lps",
                "h1",
                "fault-tree",
                "pneumatic",
            ],
        ),
        ManualSection(
            section_id="APU-4.2",
            manual_id="APU-OEM-MANUAL",
            title="Oil Leak & Thermal Runaway Fault Tree",
            standard_ref="APU-OEM-REV4 §4.2",
            language="en",
            text=(
                "Signature of compressor oil leakage (vazamento de óleo / nível baixo de óleo) and "
                "incipient thermal runaway: Oil_level low-level switch activates "
                "(oil_level_low_ratio elevated) accompanied by a rapid positive Oil_temperature "
                "slope exceeding +2.5 °C/hr (rising rapidly past 75–85 °C) while TP3 pneumatic "
                "panel pressure initially remains normal (> 8.3 bar) prior to secondary thermal "
                "seizure or downstream LPS trip. Cross-reference ISO-14224-OIL. CRITICAL "
                "DIFFERENTIATION: Do NOT misclassify as an air-dryer leak and abstain from "
                "dispatching a standard air-dryer kit. Require immediate oil-seal (retentor / "
                "vedação de óleo) and sump leak inspection, reserve the oil-seal and lubricant kit "
                "(PARTS-02), and stage a redundant APU swap for supervisor approval before bearing "
                "seizure occurs."
            ),
            tags=[
                "apu",
                "oil-leak",
                "oil_level",
                "oil_temperature",
                "thermal-runaway",
                "slope",
                "oil-seal",
                "retentor",
                "vedacao",
                "oleo",
                "seizure",
                "abstain-dryer-kit",
                "fault-tree",
            ],
        ),
        ManualSection(
            section_id="APU-4.3",
            manual_id="APU-OEM-MANUAL",
            title="Low-Pressure Switch (LPS) Wiring & Harness False-Alarm Signature",
            standard_ref="APU-OEM-REV4 §4.3",
            language="en",
            text=(
                "Signature of a false-alarm Low-Pressure Switch (LPS) electrical/harness fault: "
                "intermittent or spurious LPS=1 activations occur while analog pneumatic panel "
                "pressure TP3 remains healthy above 8.5 bar and Reservoirs pressure stays stable "
                "with normal compressor duty cycle and normal Oil_temperature. Suspicion is "
                "strongly reinforced when recent CMMS notes mention loose harness connectors, "
                "pressostato inspection, chicote repair, or folga/mau contato. Cross-reference "
                "ISO-14224-INS. Classify as an INS instrumentation check — NOT a compressor air "
                "leak. Flag sensor health (FlagSensorHealthIssue) and schedule targeted pressostato "
                "wiring/connector verification instead of an unnecessary pneumatic overhaul."
            ),
            tags=[
                "apu",
                "lps",
                "false-alarm",
                "wiring-harness",
                "chicote",
                "pressostato",
                "tp3",
                "reservoirs",
                "ins",
                "instrumentation",
                "mau-contato",
                "fault-tree",
            ],
        ),
        ManualSection(
            section_id="APU-4.4",
            manual_id="APU-OEM-MANUAL",
            title="Flatlined & Stuck Transducer Detection Protocol",
            standard_ref="APU-OEM-REV4 §4.4",
            language="en",
            text=(
                "Zero variance across 12 or more consecutive 10-second telemetry samples (>= 120 s "
                "exact constant reading, std == 0.0) on analog channels such as Oil_temperature, "
                "TP2, TP3, or Motor_current indicates an ADC freeze, open/clamped 4–20 mA loop, or "
                "frozen PLC register — NOT a healthy steady-state operating condition. Real thermal "
                "and pneumatic signals always exhibit small quantization and process noise. When "
                "stuck_sensors is non-empty, forecasting models lose physical observability: "
                "immediately emit FlagSensorHealthIssue (Tier 1) and EscalateAndAbstain (Tier 2) "
                "for instrumentation verification under ISO-14224-INS."
            ),
            tags=[
                "apu",
                "flatlined",
                "stuck-sensor",
                "stuck-transducer",
                "zero-variance",
                "adc-freeze",
                "plc",
                "oil_temperature",
                "tp2",
                "tp3",
                "flagsensorhealthissue",
                "escalateandabstain",
            ],
        ),
        ManualSection(
            section_id="APU-4.5",
            manual_id="APU-OEM-MANUAL",
            title="Motor Current Startup Inrush Transient vs. Sustained Overload",
            standard_ref="APU-OEM-REV4 §4.5",
            language="en",
            text=(
                "During compressor cut-in (unloaded-to-loaded transition), a brief Motor_current "
                "inrush spike exceeding 7.5 A for 1–2 sampling intervals is normal electromagnetic "
                "and mechanical breakaway behavior and must NOT trigger an overload alarm when "
                "startup_transient is flagged and steady-state current quickly settles below 6.0 A. "
                "Conversely, sustained Motor_current > 6.5 A combined with high COMP load duty "
                "ratio and rising Oil_temperature indicates genuine mechanical drag, bearing "
                "friction, high back-pressure, or a severe air leak requiring electrical and "
                "mechanical inspection under ISO-14224-ELP and APU-4.1."
            ),
            tags=[
                "apu",
                "motor_current",
                "startup-transient",
                "inrush",
                "overload",
                "comp",
                "mechanical-drag",
                "elp",
                "fault-tree",
            ],
        ),
        ManualSection(
            section_id="APU-5.1",
            manual_id="APU-OEM-MANUAL",
            title="Planned Maintenance & Depot Test-Run Window Protocol",
            standard_ref="APU-OEM-REV4 §5.1",
            language="en",
            text=(
                "During an active planned maintenance outage (in_planned_outage=True) or depot "
                "pneumatic purge test run (parada programada / teste de pátio), technicians "
                "intentionally vent reservoirs, cycle DV_eletric solenoids, and trigger LPS "
                "setpoints to verify relief valves and dryer towers. Telemetry anomalies observed "
                "inside an authorized maintenance window are expected test artifacts. Do NOT raise "
                "emergency work orders or dispatch unscheduled swap crews during active depot "
                "purge tests; log a diagnostic note documenting the window and resume normal "
                "anomaly triage once the asset returns to revenue service."
            ),
            tags=[
                "apu",
                "planned-maintenance",
                "planned-outage",
                "depot-test",
                "purge-test",
                "parada-programada",
                "work-order",
                "suppression",
            ],
        ),
        ManualSection(
            section_id="APU-6.1",
            manual_id="APU-OEM-MANUAL",
            title="Redundant APU Switchover Preconditions & Tier-3 OT Safety Boundary",
            standard_ref="APU-OEM-REV4 §6.1",
            language="en",
            text=(
                "Before proposing a redundant APU switchover (ScheduleAssetSwap, Tier-2 HITL), "
                "verify three deterministic preconditions: (1) standby redundant APU is healthy "
                "with no active critical fault or stuck primary sensors, (2) main reservoir "
                "pressure provides sufficient brake-interlock margin for transfer, and (3) a "
                "qualified supervisor approves the staged action proposal. HARD OT SAFETY "
                "BOUNDARY (Tier-3 Forbidden): Software agents may propose Tier-2 maintenance "
                "actions (CreateWorkOrder, ScheduleAssetSwap, ReserveSparePart, EscalateAndAbstain) "
                "for human sign-off, but must NEVER execute direct OT control commands — "
                "TripMainBreaker, ModifyVFDSetpoint, and OverrideSafetyInterlock are permanently "
                "blocked by runtime safety policy."
            ),
            tags=[
                "apu",
                "redundant",
                "switchover",
                "scheduleassetswap",
                "tier-3",
                "safety-boundary",
                "hitl",
                "tripmainbreaker",
                "modifyvfdsetpoint",
                "overridesafetyinterlock",
                "preconditions",
            ],
        ),
        # ------------------------------------------------------------------
        # Bilingual PT-BR / EN Industrial Maintenance Glossary (4 sections)
        # ------------------------------------------------------------------
        ManualSection(
            section_id="PT-GLOSSARY-01",
            manual_id="CMMS-BILINGUAL-GLOSSARY",
            title="Bilingual CMMS Glossary (PT-BR / EN): Bearings, Alignment & Rotating Machinery",
            standard_ref="CMMS-PT-EN §01",
            language="pt-en",
            text=(
                "Authentic Brazilian industrial CMMS shorthand for motors and compressors: "
                "'mancal LA' (lado acionado) = drive-end (DE) bearing; "
                "'mancal LOA' (lado oposto ao acionado) = non-drive-end (NDE) bearing; "
                "'rolamento' = rolling-element bearing; "
                "'calço / calçamento' = mounting shim / soft-foot shimming; "
                "'alinhamento a laser / alinhamento' = shaft alignment; "
                "'acoplamento' = flexible shaft coupling; "
                "'vibração anormal / ruído no mancal' = abnormal bearing vibration or noise "
                "(correlate with ISO-20816-3 and ISO-14224-VIB); "
                "'aquecimento no mancal' = bearing overheating; "
                "'folga axial/radial' = excessive bearing clearance."
            ),
            tags=[
                "pt-br",
                "glossary",
                "mancal",
                "la",
                "loa",
                "bearing",
                "calco",
                "alinhamento",
                "shim",
                "alignment",
                "rolamento",
                "vibracao",
                "acoplamento",
            ],
        ),
        ManualSection(
            section_id="PT-GLOSSARY-02",
            manual_id="CMMS-BILINGUAL-GLOSSARY",
            title="Bilingual CMMS Glossary (PT-BR / EN): Pneumatic Circuit & Air Dryer",
            standard_ref="CMMS-PT-EN §02",
            language="pt-en",
            text=(
                "Brazilian CMMS pneumatic shorthand for railway APU air systems: "
                "'secador de ar' = twin-tower desiccant air dryer (H1 separator / regeneration towers); "
                "'vazamento pneumático / vazamento de ar' = pneumatic or compressed-air leak "
                "(correlate with APU-4.1 and ISO-14224-AIR); "
                "'válvula de descarga / válvula solenoide' = discharge/purge solenoid valve (DV_eletric); "
                "'válvula de retenção' = non-return check valve; "
                "'reservatório principal' = main air reservoir (Reservoirs); "
                "'purga / drenagem' = condensate purge or tower blowdown; "
                "'filtro coalescente' = coalescing oil-mist filter; "
                "'queda de pressão no painel' = pneumatic panel pressure drop (TP3)."
            ),
            tags=[
                "pt-br",
                "glossary",
                "secador-de-ar",
                "air-dryer",
                "h1",
                "vazamento-pneumatico",
                "air-leak",
                "valvula",
                "reservatorio",
                "purga",
                "filtro",
            ],
        ),
        ManualSection(
            section_id="PT-GLOSSARY-03",
            manual_id="CMMS-BILINGUAL-GLOSSARY",
            title="Bilingual CMMS Glossary (PT-BR / EN): Oil Seals, Harnesses & Switches",
            standard_ref="CMMS-PT-EN §03",
            language="pt-en",
            text=(
                "Brazilian CMMS lubrication and electrical/instrumentation shorthand: "
                "'retentor / vedação de óleo' = shaft oil seal / oil gasket (correlate with APU-4.2 "
                "and ISO-14224-OIL); "
                "'vazamento de óleo / nível baixo de óleo' = oil leak / low oil level (Oil_level); "
                "'chicote / chicote elétrico' = wiring harness; "
                "'pressostato' = pressure switch (LPS low-pressure switch, correlate with APU-4.3); "
                "'folga / mau contato / borne frouxo' = loose contact / loose terminal block "
                "(strong indicator of ISO-14224-INS false alarm rather than mechanical fault); "
                "'sensor travado / leitura congelada' = stuck or flatlined transducer (APU-4.4); "
                "'corrente alta no motor' = high motor current (Motor_current)."
            ),
            tags=[
                "pt-br",
                "glossary",
                "retentor",
                "vedacao",
                "oleo",
                "oil-seal",
                "chicote",
                "wiring-harness",
                "pressostato",
                "lps",
                "folga",
                "mau-contato",
                "loose-contact",
                "sensor-travado",
            ],
        ),
        ManualSection(
            section_id="PT-GLOSSARY-04",
            manual_id="CMMS-BILINGUAL-GLOSSARY",
            title="Bilingual CMMS Glossary (PT-BR / EN): Outages, Swaps & Maintenance Operations",
            standard_ref="CMMS-PT-EN §04",
            language="pt-en",
            text=(
                "Brazilian CMMS planning and execution shorthand: "
                "'parada programada' = planned maintenance outage window (correlate with APU-5.1); "
                "'troca preventiva' = preventive component or unit swap (correlate with "
                "ScheduleAssetSwap / APU-6.1); "
                "'ordem de serviço (OS)' = maintenance work order (CreateWorkOrder); "
                "'teste de pátio / teste de purga' = depot test run / pneumatic purge test; "
                "'unidade reserva / redundante' = redundant standby APU skid; "
                "'inspeção preditiva' = condition-based predictive inspection; "
                "'reserva de sobressalente' = spare-part reservation (ReserveSparePart); "
                "'manutenção corretiva emergencial' = emergency corrective maintenance."
            ),
            tags=[
                "pt-br",
                "glossary",
                "parada-programada",
                "planned-outage",
                "troca-preventiva",
                "preventive-swap",
                "ordem-de-servico",
                "teste-de-patio",
                "sobressalente",
            ],
        ),
        # ------------------------------------------------------------------
        # Spare Parts & Maintenance Lead-Time Reference (2 sections)
        # ------------------------------------------------------------------
        ManualSection(
            section_id="PARTS-01",
            manual_id="APU-SPARES-CATALOG",
            title="Spare Parts & Lead-Time Reference: Pneumatic, Air-Dryer & Switch Kits",
            standard_ref="SPARES-CAT-2026 §01",
            language="en",
            text=(
                "Standard pneumatic and instrumentation spare kits for railway APU maintenance "
                "(reserve via Tier-2 ReserveSparePart before dispatch): "
                "SP-DRYER-KIT (H1 twin-tower desiccant cartridges, coalescing filter, O-rings) — "
                "depot stock min 4 units, replenishment lead time 5 business days, install time 2.5 h; "
                "SP-DV-VALVE (DV_eletric purge solenoid and check-valve assembly) — depot stock min "
                "3 units, lead time 7 business days, install time 1.5 h; "
                "SP-LPS-HARNESS (calibrated LPS pressostato pressure switch + sealed IP67 wiring "
                "harness / chicote) — depot stock min 6 units, lead time 3 business days, install "
                "time 1.0 h. Do NOT reserve SP-DRYER-KIT for oil-seal or LPS wiring faults."
            ),
            tags=[
                "parts",
                "spares",
                "lead-time",
                "air-dryer",
                "desiccant",
                "dv-valve",
                "lps",
                "harness",
                "reservesparepart",
                "inventory",
            ],
        ),
        ManualSection(
            section_id="PARTS-02",
            manual_id="APU-SPARES-CATALOG",
            title="Spare Parts & Lead-Time Reference: Oil Seals, Bearings, Sensors & Swap Skids",
            standard_ref="SPARES-CAT-2026 §02",
            language="en",
            text=(
                "Lubrication, rotating-assembly, and heavy-exchange APU spares (reserve via Tier-2 "
                "ReserveSparePart): "
                "SP-OIL-SEAL-KIT (compressor shaft oil seal / retentor, sump gasket, 10 L synthetic "
                "ISO VG 68 compressor oil) — depot stock min 4 units, lead time 4 business days, "
                "install time 3.0 h (primary kit for APU-4.2 oil leak); "
                "SP-BEARING-SET (matched DE/NDE mancal LA/LOA deep-groove motor bearings + shims / "
                "calços) — depot stock min 2 sets, lead time 10 business days, install time 6.0 h; "
                "SP-XDCR-PACK (4–20 mA TP2/TP3 pressure & PT100 Oil_temperature transducer pack) — "
                "depot stock min 5 units, lead time 5 business days, install time 1.5 h; "
                "SP-APU-SKID (pre-tested drop-in complete APU exchange skid) — strategic depot "
                "buffer 1 unit, overhaul turnaround 21 business days, swap duration 4.0 h."
            ),
            tags=[
                "parts",
                "spares",
                "lead-time",
                "oil-seal",
                "retentor",
                "bearing",
                "mancal",
                "transducer",
                "apu-skid",
                "reservesparepart",
                "inventory",
            ],
        ),
    ]


def default_manual_corpus() -> ManualCorpus:
    """Build and return the default 20-section industrial troubleshooting ManualCorpus."""
    return ManualCorpus(_build_default_sections())
