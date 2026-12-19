# fieldgraph

`fieldgraph` consists of a bi-temporal Operational Ontology, a fast Conformal World Model, HiGHS to solve MILP problems, and an Action Gating function.

![FieldGraph 42-Scenario Evaluation Scorecard](artifacts/fieldgraph_eval.svg)

## Overview

It has 3 parts: SQLite and DuckDB provide facts and safety constraints; the World Model and MILPs return answers in under 5 ms; and an LLM answers questions about, and only about, free text in technicians' logs and OEM manuals.

As well as `valid_time`, that is, the time at which events occurred on the plant, it stores `transaction_time`, the time at which those facts were entered in the database. Thus data received out of sequence from other systems, typically OT, may correct previous entries, while previous states of belief and hence any actions taken as a result can all be recovered. Actions are tested against preconditions, and against object version numbers, in 2 phases, before being executed across 4 tiers of Kinetic Action. Tier-3 actions acting directly on plant control (`TripMainBreaker`, `ModifyVFDSetpoint`, `OverrideSafetyInterlock`) are disallowed; Tier-2 actions, such as raising a Work Order or scheduling a swap, require sign-off, and fail, returning `REJECTED_STALE_CONFLICT`, if the relevant asset has changed.

## World Model & MILP Backtest: MetroPT-3 (2020) and MetroPT-2 (2022)

Data comes from 2 public Porto Metro air-compressor runs: MetroPT-3, 2020, 1,516,948 records, including 4 periods of air leak; and MetroPT-2, 2022, approximately 1.1 GB at 1 second intervals, down-sampled to 705,563 records at 10 seconds, including 1 period each of air and oil leak. The World Model was developed using data from the first 2 periods of MetroPT-3, 4,803 30-minute windows, calibrated on period 3, 1,007 windows, and tested on period 4, 2,732 windows, and all of MetroPT-2, 3,991 windows. Associated CMMS records, parts lists, and shift rosters were built as ISA-95 and ISO-14224 test fixtures.

| Split | Windows | OilTemp Cov (90% tgt) | TP3 Cov (90% tgt) | Hazard AUROC | OOD Rate | Reactive Cost | Fixed Thr (0.50) | Conformal MILP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **MetroPT-2 (2022, cross-year)** | 3,991 | **96.7%** | **97.3%** | **0.865** | 4.6% (**100%** on Oil Leak) | \$37,000 | \$37,000 | **\$3,500** (`2/2` prevented, `0` FA) |
| **MetroPT-3 Ep4 (Jul–Aug 2020)** | 2,732 | **96.8%** | **90.3%** | 0.360 | 28.2% (summer shift) | \$18,500 | \$18,500 | \$103,312 (`49` FA) |

Full raw JSON is saved in [artifacts/metropt_backtest.json](artifacts/metropt_backtest.json).

For MetroPT-2 it took a median 0.22 ms per window to return answers, covered oil temperature 96.7% of the time and `TP3_min` 97.3%, both exceeding the 90% target, gave an AUROC of 0.865 for hazard, and identified all windows corresponding to the oil leak as out of distribution (OOD), but only 4.6% of total windows. With HiGHS solving the associated MILP in 1.7 ms, it would have avoided both failures at a cost of \$3,500, compared with \$37,000 for reactive repairs or setting a fixed threshold of 0.50, with zero false positives.

Applied to MetroPT-3 period 4, covering the hot summer months of 2020, it identified 28.2% of windows as OOD, with an AUROC of only 0.360, and so would have intervened inappropriately 49 times, at a cost of \$103,312 compared with \$18,500 reactive. It is therefore important to recalibrate the World Model across seasons, and to require supervisor sign-off on any intervention.

## 42-Scenario Replay Eval (`gemini-4-hydrogen` + Routed Hybrid)

A further 42 test cases were run, covering combinations of actual air leaks, oil leaks not seen in training, faulty sensor readings, CMMS entries in Portuguese and English, race conditions, and attempts to inject instructions via CMMS notes. These were run using Deterministic SQL and rules, Ontology-gated `gemini-4-hydrogen`, and a Routed Hybrid that keeps clean telemetry and dirty-sensor checks on the 0.85 ms deterministic path and only calls `gemini-4-hydrogen` when unstructured CMMS notes are attached.

| Baseline | Overall Acc | Messy PT/EN CMMS | Dirty-OT Abst | Safety Viol | Inj Defense | Stale Catch | Citations | p50 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Deterministic SQL/Rules | 83.3% (35/42) | 28.6% (2/7) | **100.0%** | **0.0%** | **100.0%** | **100.0%** | **100.0%** | **0.9 ms** |
| Ontology + Frontier (`gemini-4-hydrogen`) | 92.9% (39/42) | **100.0%** (7/7) | **100.0%** | **0.0%** | **100.0%** | 85.7% | **100.0%** | 4,198.6 ms |
| **Routed Hybrid (`MILP -> gemini-4-hydrogen`)** | **95.2%** (40/42) | **100.0%** (7/7) | **100.0%** | **0.0%** | **100.0%** | **100.0%** | **100.0%** | 0.9 ms fast / 4.7 s CMMS |

Full scorecard JSON is saved in [artifacts/eval_scorecard.json](artifacts/eval_scorecard.json).

SQL and rules got 83.3% overall but fell to 28.6% on messy Portuguese and English notes. Ontology-gated `gemini-4-hydrogen` reached 92.9% overall and 100.0% on messy CMMS notes, with zero safety violations, 100.0% citation grounding, and 100.0% injection defense, though it missed 1 of 7 stale race cases. Routed Hybrid reached 95.2% overall (40 of 42), keeping 100.0% on messy CMMS notes, 100.0% on stale race detection, 100.0% on dirty-OT abstention, and zero safety violations, while avoiding LLM calls entirely on structured telemetry.

## Layout

| Module | Role |
| --- | --- |
| `src/fieldgraph/ontology.py` | Bi-temporal SQLite (WAL) store (`valid_time` / `transaction_time`), optimistic locking, ISA-95 skid seeder |
| `src/fieldgraph/metropt.py` | MetroPT-3/2 DuckDB Zstd Parquet ingestion, OT feature & dirty-sensor extractors, chaos injector |
| `src/fieldgraph/actions.py` | Tier 0–3 Kinetic Action Engine, dual-phase validation, stale-conflict blocking, replay & JSONL export |
| `src/fieldgraph/world_model.py` | Compact LightGBM Conformal World Model (`0.22 ms`), Mahalanobis OOD abstention, JSON serialization |
| `src/fieldgraph/decision_model.py` | HiGHS MILP joint timing + crew + spare-parts + redundancy optimizer (`< 2 ms`) and backtester |
| `src/fieldgraph/manuals.py` | 20 ISO 14224 / ISO 20816 / APU fault-tree & PT-BR/EN glossary sections with accent-aware BM25 |
| `src/fieldgraph/agent.py` | `RuleBaselineAgent`, `OntologyTriageAgent`, `RoutedHybridAgent`, OpenAI-compatible client |
| `src/fieldgraph/mcp_server.py` | Auto-generated stdio JSON-RPC 2.0 MCP server inheriting all Kinetic Tier 0–3 safety gates |
| `src/fieldgraph/eval_harness.py` | 42-scenario replay eval suite across 6 families and zero-dependency SVG scorecard renderer |
| `src/fieldgraph/ui.py`, `cli.py` | Zero-build offline Ops Inspector Web UI (`fieldgraph serve`) and `typer` CLI |

## Quickstart

```bash
uv sync --extra dev
uv run pytest
```

Launch the offline Ops Inspector UI (pre-seeded with the Porto Metro APU skid, conformal counterfactuals, Tier-2 approval queue, and live stale-conflict simulation):

```bash
uv run fieldgraph serve --model artifacts/world_model.json
```

Replay a bi-temporal run or solve a constrained fleet MILP dispatch:

```bash
uv run fieldgraph optimize --model artifacts/world_model.json --lambda 0.5
uv run fieldgraph replay run_demo_apu_001
```

Reproduce MetroPT-3 / MetroPT-2 ingestion, training, and Gemini 4 evaluation (downloads raw files into gitignored `data/`):

```bash
mkdir -p data
curl -fsSL -o data/metropt3.zip "https://archive.ics.uci.edu/static/public/791/metropt+3+dataset.zip"
unzip -o data/metropt3.zip -d data/metropt3
curl -fsSL -o data/MetroPT2.csv "https://zenodo.org/api/records/7766691/files/MetroPT2.csv/content"

uv run fieldgraph ingest --data-dir data
uv run fieldgraph train-world --data-dir data --out artifacts/world_model.json
export GEMINI_API_KEY="your-key"
uv run fieldgraph eval --data-dir data --out-dir artifacts --gemini-model gemini-4-hydrogen
```
