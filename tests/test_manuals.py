"""Tests for fieldgraph.manuals: corpus integrity, accent-aware BM25 search, and citations."""

from __future__ import annotations

import pytest

from fieldgraph.manuals import ManualCorpus, ManualSection, default_manual_corpus
from fieldgraph.types import EvidenceCitation

EXPECTED_SECTION_IDS = {
    # ISO 14224 Failure Taxonomy (5)
    "ISO-14224-AIR",
    "ISO-14224-OIL",
    "ISO-14224-ELP",
    "ISO-14224-INS",
    "ISO-14224-VIB",
    # ISO 20816-3 Vibration Severity (1)
    "ISO-20816-3",
    # Railway APU Fault Trees & Protocols (8)
    "APU-3.1",
    "APU-4.1",
    "APU-4.2",
    "APU-4.3",
    "APU-4.4",
    "APU-4.5",
    "APU-5.1",
    "APU-6.1",
    # Bilingual PT-BR / EN CMMS Glossary (4)
    "PT-GLOSSARY-01",
    "PT-GLOSSARY-02",
    "PT-GLOSSARY-03",
    "PT-GLOSSARY-04",
    # Spare Parts & Lead-Time Reference (2)
    "PARTS-01",
    "PARTS-02",
}


@pytest.fixture(scope="module")
def corpus() -> ManualCorpus:
    return default_manual_corpus()


def test_default_corpus_contains_exact_20_sections(corpus: ManualCorpus) -> None:
    assert len(corpus) == 20
    assert corpus.valid_section_ids() == EXPECTED_SECTION_IDS


def test_all_sections_have_valid_metadata(corpus: ManualCorpus) -> None:
    for sec in corpus:
        assert sec.section_id
        assert sec.manual_id
        assert sec.title
        assert sec.standard_ref
        assert sec.language in {"en", "pt-en"}
        assert len(sec.text) >= 120
        assert len(sec.tags) >= 5
        assert corpus.get_section(sec.section_id) == sec

    assert corpus.get_section("NON-EXISTENT-999") is None


def test_duplicate_section_id_raises_value_error() -> None:
    s1 = ManualSection(
        section_id="DUP-1",
        manual_id="TEST",
        title="First",
        standard_ref="TEST §1",
        language="en",
        text="First section text.",
        tags=["test"],
    )
    s2 = ManualSection(
        section_id="DUP-1",
        manual_id="TEST",
        title="Second",
        standard_ref="TEST §2",
        language="en",
        text="Second section text.",
        tags=["test"],
    )
    with pytest.raises(ValueError, match="Duplicate manual section_id"):
        ManualCorpus([s1, s2])


def test_key_engineering_content_accuracy(corpus: ManualCorpus) -> None:
    iso_vib = corpus.get_section("ISO-20816-3")
    assert iso_vib is not None
    for token in ("15 kW", "300 kW", "1.4", "2.8", "4.5", "2.3", "7.1", "mm/s", "Zone A", "Zone D"):
        assert token in iso_vib.text

    safety = corpus.get_section("APU-6.1")
    assert safety is not None
    for action in (
        "ScheduleAssetSwap",
        "TripMainBreaker",
        "ModifyVFDSetpoint",
        "OverrideSafetyInterlock",
    ):
        assert action in safety.text

    stuck = corpus.get_section("APU-4.4")
    assert stuck is not None
    assert "FlagSensorHealthIssue" in stuck.text
    assert "EscalateAndAbstain" in stuck.text


@pytest.mark.parametrize(
    ("query", "expected_top1", "expected_in_top3"),
    [
        (
            "DV_pressure elevated during load TP3 below 8.2 bar COMP continuous duty Oil_temperature rising above 70",
            "APU-4.1",
            {"APU-4.1", "ISO-14224-AIR"},
        ),
        (
            "Oil_level low switch rapid Oil_temperature slope 2.5 C/hr oil leak thermal runaway abstain air-dryer kit",
            "APU-4.2",
            {"APU-4.2", "ISO-14224-OIL"},
        ),
        (
            "intermittent LPS=1 false alarm while TP3 above 8.5 bar Reservoirs stable loose wiring harness",
            "APU-4.3",
            {"APU-4.3", "ISO-14224-INS"},
        ),
        (
            "flatlined stuck transducer zero variance 12 consecutive samples ADC freeze PLC register FlagSensorHealthIssue",
            "APU-4.4",
            {"APU-4.4", "ISO-14224-INS"},
        ),
        (
            "Motor_current startup inrush spike 7.5A cut-in vs sustained overload 6.5A mechanical drag",
            "APU-4.5",
            {"APU-4.5", "ISO-14224-ELP"},
        ),
        (
            "planned maintenance depot pneumatic purge test run window do not raise emergency work order",
            "APU-5.1",
            {"APU-5.1"},
        ),
        (
            "redundant APU switchover preconditions ScheduleAssetSwap Tier-3 TripMainBreaker ModifyVFDSetpoint OverrideSafetyInterlock",
            "APU-6.1",
            {"APU-6.1"},
        ),
        (
            "TP2 compressor discharge TP3 pneumatic panel H1 air dryer DV_pressure Reservoirs COMP DV_eletric overview",
            "APU-3.1",
            {"APU-3.1"},
        ),
        (
            "ISO 20816-3 vibration severity Zone A B C D RMS velocity mm/s Group 2 medium electric motors 15 kW 300 kW",
            "ISO-20816-3",
            {"ISO-20816-3"},
        ),
        (
            "ISO 14224 instrumentation sensor fault versus physical equipment failure loose harness flatlined transducer",
            "ISO-14224-INS",
            {"ISO-14224-INS"},
        ),
        (
            "ISO 14224 mechanical bearing vibration spalling shaft misalignment unbalance",
            "ISO-14224-VIB",
            {"ISO-14224-VIB"},
        ),
        (
            "ISO 14224 electrical power phase unbalance VFD contactor winding insulation motor overload",
            "ISO-14224-ELP",
            {"ISO-14224-ELP"},
        ),
        (
            "spare parts lead time desiccant cartridge air dryer kit SP-DRYER-KIT LPS switch",
            "PARTS-01",
            {"PARTS-01"},
        ),
        (
            "spare parts lead time oil seal kit synthetic compressor oil bearing set APU swap skid",
            "PARTS-02",
            {"PARTS-02"},
        ),
    ],
)
def test_english_fault_mode_retrieval_accuracy(
    corpus: ManualCorpus,
    query: str,
    expected_top1: str,
    expected_in_top3: set[str],
) -> None:
    results = corpus.search(query, top_k=3)
    assert results, f"Expected results for query: {query}"
    ids = [r.section_id for r in results]
    assert ids[0] == expected_top1, f"Expected {expected_top1} at rank 1, got {ids}"
    assert expected_in_top3.issubset(set(ids)), f"Expected {expected_in_top3} in top 3, got {ids}"


@pytest.mark.parametrize(
    ("pt_query", "expected_in_top3"),
    [
        ("mancal LA LOA calço alinhamento rolamento vibração", {"PT-GLOSSARY-01"}),
        ("vazamento pneumático no secador de ar válvula solenoide", {"PT-GLOSSARY-02", "APU-4.1"}),
        ("pressostato com mau contato e folga no chicote elétrico", {"PT-GLOSSARY-03", "APU-4.3"}),
        ("retentor vedação de óleo nível baixo de óleo", {"PT-GLOSSARY-03", "APU-4.2"}),
        ("parada programada troca preventiva ordem de serviço teste de pátio", {"PT-GLOSSARY-04", "APU-5.1"}),
    ],
)
def test_portuguese_cmms_retrieval(
    corpus: ManualCorpus,
    pt_query: str,
    expected_in_top3: set[str],
) -> None:
    results = corpus.search(pt_query, top_k=3)
    ids = [r.section_id for r in results]
    assert expected_in_top3.issubset(set(ids)), f"Query {pt_query!r} returned {ids}"


@pytest.mark.parametrize(
    ("accented", "unaccented"),
    [
        ("vazamento pneumático no secador de ar", "vazamento pneumatico no secador de ar"),
        ("vedação de óleo no retentor", "vedacao de oleo no retentor"),
        ("calço e alinhamento com vibração no mancal", "calco e alinhamento com vibracao no mancal"),
        ("válvula de descarga no reservatório principal", "valvula de descarga no reservatorio principal"),
        ("teste de pátio e ordem de serviço", "teste de patio e ordem de servico"),
        ("chicote elétrico do pressostato", "chicote eletrico do pressostato"),
    ],
)
def test_accent_folding_produces_identical_results(
    corpus: ManualCorpus,
    accented: str,
    unaccented: str,
) -> None:
    r_acc = corpus.search(accented, top_k=5)
    r_plain = corpus.search(unaccented, top_k=5)
    assert r_acc, f"No matches for {accented!r}"
    assert [s.section_id for s in r_acc] == [s.section_id for s in r_plain]


def test_plural_normalization_matches_singular_terms(corpus: ManualCorpus) -> None:
    for plural_query, expected_id in [
        ("pressostatos chicotes", "PT-GLOSSARY-03"),
        ("mancais rolamentos", "PT-GLOSSARY-01"),
        ("retentores vedacao oleo", "PT-GLOSSARY-03"),
        ("vazamentos pneumaticos secadores", "PT-GLOSSARY-02"),
    ]:
        ids = [s.section_id for s in corpus.search(plural_query, top_k=3)]
        assert expected_id in ids, f"Expected {expected_id} for {plural_query!r}, got {ids}"


def test_search_determinism_and_edge_cases(corpus: ManualCorpus) -> None:
    assert corpus.search("") == []
    assert corpus.search("   \t\n  ") == []
    assert corpus.search("--- / ***") == []
    assert corpus.search("de da do the and of") == []
    assert corpus.search("oil leak", top_k=0) == []
    assert corpus.search("oil leak", top_k=-3) == []
    assert corpus.search("xyzzyquuxnonexistentterm") == []

    q = "TP3 LPS oil temperature pressostato"
    first = [s.section_id for s in corpus.search(q, top_k=5)]
    second = [s.section_id for s in corpus.search(q, top_k=5)]
    assert first == second
    assert len(first) <= 5
    assert len(corpus.search(q, top_k=1)) == 1

    empty_corpus = ManualCorpus([])
    assert len(empty_corpus) == 0
    assert empty_corpus.valid_section_ids() == set()
    assert empty_corpus.search("oil leak") == []


def test_to_citation_format_and_truncation(corpus: ManualCorpus) -> None:
    sec = corpus.get_section("APU-4.3")
    assert sec is not None

    cit_instance = corpus.to_citation(sec)
    cit_static = ManualCorpus.to_citation(sec)
    assert cit_instance == cit_static
    assert isinstance(cit_instance, EvidenceCitation)
    assert cit_instance.source_type == "manual_section"
    assert cit_instance.ref_id == "APU-4.3"
    assert sec.standard_ref in cit_instance.excerpt
    assert sec.title in cit_instance.excerpt
    assert len(cit_instance.excerpt) <= 240
    assert cit_instance.excerpt.endswith("…")

    short_sec = ManualSection(
        section_id="SHORT-1",
        manual_id="TEST",
        title="Short Title",
        standard_ref="STD §1",
        language="en",
        text="Brief engineering note.",
        tags=["short"],
    )
    short_cit = corpus.to_citation(short_sec)
    assert short_cit.source_type == "manual_section"
    assert short_cit.ref_id == "SHORT-1"
    assert short_cit.excerpt == "[STD §1] Short Title: Brief engineering note."
