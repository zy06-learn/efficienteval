#!/usr/bin/env python3
"""Correct the latencies that were measured while another verifier used the same GPU.

In the scoring run of the test side, four local verifiers overlapped in time. For every row timed
during an overlap,

    corrected latency = measured latency / f,
    f = (ms per input token of these rows) / (ms per input token of the same verifier on the
        training rows of the same corpus, where each verifier ran alone).

All other rows keep their measured latency. Reads the uncorrected files in ../before/, compares
the result with 00_inputs/p1_scoring/ and prints the factors. It writes nothing.
"""
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parents[2]
TRAIN = pd.read_parquet(EXP / "00_inputs" / "TRAIN.parquet")
MATRIX = pd.read_parquet(EXP.parent / "results" / "unified_summary_verifiers_v1"
                         / "ROUTER_TRAINING_MATRIX.parquet")   # it also holds the token counts
MATRIX = MATRIX[MATRIX["episode_key"].isin(TRAIN["episode_key"])]
# start (seconds of the day) and duration of each job, from the launch log
JOBS = {"factcg": (50902, 1163), "wecheck": (51465, 1458), "hhem": (51626, 671),
        "minicheck_dbta": (52065, 1349)}
PAIRS = {"ragtruth_test": "ragtruth_train", "cogensumm_test": "cogensumm_val",
         "unisumeval_dev": "unisumeval_train"}

for v, (start, length) in JOBS.items():
    d = pd.read_parquet(EXP / "12_correction" / "before" / f"{v}.parquet")   # rows in run order
    ms = d["latency_total_ms"].fillna(0).to_numpy(float)
    end = start + length - ms.sum() / 1e3 + np.cumsum(ms) / 1e3     # the model is loaded first
    others = [(a, a + n) for o, (a, n) in JOBS.items() if o != v]
    hit = np.array([any(e - m / 1e3 < b and e > a for a, b in others) for e, m in zip(end, ms)])
    new, tokens = ms.copy(), d["semantic_input_tokens"].to_numpy(float)
    for test_key, train_key in PAIRS.items():
        rows = (d["dataset_key"] == test_key).to_numpy() & hit
        if not rows.any():
            continue
        t = MATRIX[MATRIX["dataset_key"] == train_key]
        alone = t[f"latency_ms__{v}"].sum() / t[f"semantic_tokens__{v}"].sum()
        f = ms[rows].sum() / tokens[rows].sum() / alone
        new[rows] = ms[rows] / f
        print(f"{v:15s} {test_key:15s} {rows.sum():4d} rows  f = {f:.2f}")
    shipped = pd.read_parquet(EXP / "00_inputs" / "p1_scoring" / f"{v}.parquet")
    shipped = shipped.set_index("episode_key")["latency_total_ms"].reindex(d["episode_key"])
    assert np.allclose(shipped.fillna(0), new, rtol=0, atol=1e-9), v
print("the corrected latencies in 00_inputs/p1_scoring are reproduced")
