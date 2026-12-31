# Zero-shot routing with normalized features

**Question.** The router transfers poorly to an unseen corpus. Does it transfer better when each of
the six features is normalized within its corpus, which needs no target labels?

**Design.** Each corpus is held out in turn, and the router is fitted on the other three (Protocol
B, ten seeds, no tuning). The statistics for the normalization come from the unlabeled features of
each corpus's own training rows, the held-out corpus included. No test row and no label of the
held-out corpus is used.

| Arm | Feature value |
|---|---|
| `none` | unchanged; must reproduce the published zero-shot router |
| `zscore` | minus the corpus mean, divided by the corpus standard deviation |
| `quantile` | mid-rank in the corpus distribution |

## Results (AUROC, means over ten seeds)

| Held-out corpus | Target corpus: none / z-score / quantile | Four-corpus mixture: none / z-score / quantile |
|---|---|---|
| FRANK | 0.833 / 0.796 / 0.705 | 0.802 / 0.775 / 0.731 |
| CoGenSumm | 0.652 / 0.689 / 0.687 | 0.817 / 0.820 / 0.821 |
| UniSumEval | 0.537 / 0.538 / 0.522 | 0.754 / 0.772 / 0.793 |
| RAGTruth | 0.543 / 0.591 / 0.606 | 0.767 / 0.788 / 0.804 |

Neither variant improves AUROC on all corpora, so the router keeps the original features.
`results/SUMMARY.csv` holds the full table of the paper: AUROC with the paired bootstrap interval of
the change (`delta_auroc`, `lo`, `hi`), balanced accuracy, FNR, FPR and latency. FNR is the share of
unsupported summaries accepted as supported. `results/GATE.json` shows that the `none` arm matches
the published AUROC, balanced accuracy and latency.

## Running it

```bash
export AFR_ROOT="$PWD/code" AFR_INPUTS="$PWD/code/experiments/00_inputs"
for c in cogensumm frank ragtruth unisumeval; do
  python code/experiments/13_zero_shot_normalization/code/norm_zero_shot.py run $c
done
python code/experiments/13_zero_shot_normalization/code/norm_zero_shot.py report
```

It runs on CPU. Outputs go to `13_zero_shot_normalization/runs/` unless `V3_RUN_DIR` is set.
