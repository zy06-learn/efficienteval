# Correction of four verifiers' test-side outputs (2026-12-29)

The test-side scoring run (1,667 rows: CoGenSumm test, RAGTruth test, UniSumEval dev) had two
faults. They touch four of the fifteen fixed verifiers. The router, its three pool members, the
training side and the FRANK rows are not affected.

| Fault | Verifiers | What was wrong | Correction |
|---|---|---|---|
| Scores | HHEM | transformers 5 does not tie the encoder embedding of the checkpoint, so it stayed at zero and every row received the score 0.5021 | the embedding is tied in `HHEMScorer` (`code/verifier_wrappers/candidate_verifiers.py`) and all 1,667 rows are rescored |
| Latency | HHEM, WeCheck, MiniCheck-DBTA, and 116 UniSumEval rows of FactCG | the rows were timed while another verifier used the same GPU | the measured latency is divided by the slowdown per input token, relative to the training rows of the same corpus, where each verifier ran alone |

The corrected latencies are estimates. They are not a new timing run.

## Effect on the main tables

| | Protocol A, before | after | Protocol B, before | after |
|---|---:|---:|---:|---:|
| HHEM, AUROC | 0.6245 | 0.6285 | 0.6652 | 0.6876 |
| HHEM, ms | 149.6 | 94.3 | 223.3 | 77.7 |
| WeCheck, ms | 359.3 | 250.3 | 496.0 | 209.4 |
| FactCG, ms | 429.9 | 388.7 | 427.5 | 318.9 |
| MiniCheck-DBTA, ms | 473.3 | 418.9 | 480.6 | 337.6 |

HHEM remains separably worse than the router in both protocols, and no fixed verifier is both more
accurate and faster than the router. HHEM is now faster than the router.

## Files that hold the corrected values

| Location under `code/experiments/` | Content |
|---|---|
| `00_inputs/p1_scoring/` | `hhem`, `wecheck`, `factcg`, `minicheck_dbta` |
| `01_main_experiment/` | `01_main_tables/`, `02_latency/`, `03_threshold_and_risk/`, `10_row_level/` |
| `03_ablation_extended/01_tables/` | `E1_PERCORPUS*.csv`, `E1b_PERCORPUS_SELECTED.csv` |
| `09_live_and_controls/results/` | `A_SIGNIFICANCE.csv`, `B_SIGNIFICANCE.csv` |
| `10_revision_experiments/results/` | `E16`, `E19` (`POOLSIZE_METRICS.csv`), `E21`, `E23` (`EXP2_PERCORPUS.csv`) |
| `11_label_budget/results/` | `*_PER_SEED.csv`, `*_SUMMARY.csv` |

Only rows that involve the four verifiers changed. `E19` and `E21` come from rerunning
`p10_poolsize_metrics.py` and `p8b_mixture_fix.py` on the corrected inputs. The other tables come
from `code/rebuild_tables.py`.

## Files that keep the earlier values

These are records of earlier runs. For the four verifiers they still show the values before the
correction, and the paper does not report those rows: `cross_stage_contract/part1_main_pooled/`,
`10_revision_experiments/results/E08_*`, the test-side files of
`10_revision_experiments/results/E22_*`, all logs, gates and provenance files, and `archived_notes.tex`.

## Contents

| | |
|---|---|
| `before/` | the four scoring files before the correction |
| `code/correct_latency.py` | derives the corrected latencies from `before/` and checks them against `00_inputs/` |
| `code/rebuild_tables.py` | rebuilds the tables; with the old inputs it must first reproduce the published rows |
