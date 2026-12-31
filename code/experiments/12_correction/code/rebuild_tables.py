#!/usr/bin/env python3
"""Rebuild the published tables after the correction of four verifiers' test-side scoring outputs.

usage: rebuild_tables.py BEFORE PART
  BEFORE  code/experiments of the release before the correction (a second checkout of 5c4c6c1)
  PART    main_A main_B percorpus_A percorpus_B x1 x1m, then sig_A sig_B exp2, which read the
          rebuilt row-level files; parts can run side by side

Each part recomputes the affected rows twice. With the old inputs it must reproduce the rows of
BEFORE; only then are the rows for the corrected inputs written into this checkout. Rows of the
router and of the eleven unaffected verifiers are copied unchanged.
"""
import os
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
EXP = Path(__file__).resolve().parents[2]
BEFORE, PART = Path(sys.argv[1]).resolve(), sys.argv[2]
os.environ.update(AFR_ROOT=str(EXP.parent), AFR_INPUTS=str(EXP / "00_inputs"),
                  V3_RUN_DIR=tempfile.mkdtemp())
sys.path[:0] = [str(EXP.parent), str(EXP), str(EXP / "08_routing_code"),
                str(EXP / "10_revision_experiments" / "code")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

import core  # noqa: E402
import protocol_core as V  # noqa: E402
import part1c_main_full as M  # noqa: E402
import p7_percorpus_full as Q  # noqa: E402

AFFECTED = ["hhem", "wecheck", "factcg", "minicheck_dbta"]
FIXED = [f"fixed::{v}" for v in AFFECTED]
WORKERS = 4


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def close(a, b, tol, what):
    d = np.nanmax(np.abs(np.asarray(a, float) - np.asarray(b, float)))
    assert d <= tol, f"{what}: the old inputs do not reproduce the published value ({d:.2e})"


def frames(inputs):
    V._DATA, V._SCORES = inputs, inputs / "p1_scoring"
    train, test, both, verifiers = V.load(with_test_labels=True)
    return {"TRAIN": train, "B": test, "A": both, "verifiers": verifiers}


OLD, NEW = frames(BEFORE / "00_inputs"), frames(EXP / "00_inputs")


def lat(frame, v):
    return frame[f"latency_ms__{v}"].to_numpy(float)


def labels(frame):
    return frame["label_supported"].to_numpy(int)


# ------------------------------------------------------------------ main experiment
def splits(data, k, seed):
    """(fit, validation, evaluation, positions of the evaluation rows) of part1c."""
    if k == "B":
        held = V.stratified_group_split(data["TRAIN"], seed)
        yield (data["TRAIN"].loc[~held].reset_index(drop=True),
               data["TRAIN"].loc[held].reset_index(drop=True), data["B"], np.arange(len(data["B"])))
        return
    fold = V.folds_stratified(data["A"], seed)
    for te, va, tr in V.rotations():
        pos = np.flatnonzero(fold == te)
        yield (data["A"].loc[np.isin(fold, tr)].reset_index(drop=True),
               data["A"].loc[fold == va].reset_index(drop=True),
               data["A"].iloc[pos].reset_index(drop=True), pos)


def fixed_seed(args):
    data, k, v, si = args
    n = len(data[k])
    out = {s: np.zeros(n) for s in ["prob", "prob1"] + [f"{t}_{r}" for t in ("thr", "thr1")
                                                        for r in M.RULES]}
    for fit, val, ev, pos in splits(data, k, M.SEEDS[si]):
        raw = M.fixed_raw(fit, val, ev, v)
        q, t2, t1, _ = M._stage2(raw["p_val"], labels(val),
                                 val["content_doc_key"].astype(str).to_numpy(), raw["p_ev"])
        out["prob"][pos], out["prob1"][pos] = q, raw["p_ev"]
        for r in M.RULES:
            out[f"thr_{r}"][pos], out[f"thr1_{r}"][pos] = t2[r], t1[r]
    return out


def system_rows(z, s, k):
    """Every row that part1c.report writes for one system, except the bootstrap."""
    y, ds, key = z["y"].astype(int), z["corpus"].astype(str), s.replace("::", "__")
    P, MS, MS1 = z[f"prob__{key}"], z[f"ms_full__{key}"], z[f"ms_part1__{key}"]
    main = M._agg(y, P, MS, z[f"thr_mcc__{key}"])
    part1 = M._agg(y, P, MS1, z[f"thr_mcc__{key}"])
    main.update({"mean_calls": 1.0, "ms_part1_basis": part1["ms"],
                 "p95_ms_part1_basis": part1["p95_ms"]}, **M._per_corpus(y, P, ds))
    rules = {}
    for r in M.RULES:
        rules[r] = {**M._agg(y, P, MS, z[f"thr_{r}__{key}"]),
                    "mean_threshold": float(z[f"thr_{r}__{key}"].mean())}
    grid, err = M._risk_coverage_curve(y, P, z[f"thr_mcc__{key}"])
    one = M._agg(y, z[f"prob1__{key}"], MS, z[f"thr1_mcc__{key}"])
    stage = {f"{m}_{t}": x[m] for m in ("auroc", "ece", "brier")
             for t, x in (("stage1", one), ("stage2", main))}
    stage.update({f"d_{m}": main[m] - one[m] for m in ("auroc", "ece", "brier")})
    return {"main": main, "rules": rules, "risk": dict(zip(np.round(grid, 6), err)),
            "stage": stage}


def write_rows(name, updates, where, tol=1e-9, sort=None):
    """updates: {row key: (old values, new values)}; `where` turns a row into its key."""
    t = read(BEFORE / name)
    seen = set()
    for i, row in t.iterrows():
        k = where(row)
        if k not in updates:
            continue
        seen.add(k)
        old, new = updates[k]
        for c in [c for c in t.columns if c in new]:
            if isinstance(new[c], str):
                assert old[c] == row[c]
            else:
                close(old[c], row[c], tol, f"{name} {k} {c}")
            t.at[i, c] = new[c]
    assert seen == set(updates), f"{name}: no row for {set(updates) - seen}"
    if sort:
        t = t.sort_values(sort, ascending=False)
    t.to_csv(EXP / name, index=False)
    print("wrote", name, flush=True)


def main_part(k):
    d = "01_main_experiment"
    z = dict(np.load(BEFORE / d / "10_row_level" / f"probs_{k}.npz", allow_pickle=False))
    pos = pd.Series(np.arange(len(OLD[k])), index=OLD[k].episode_key.astype(str))
    pos = pos.reindex(z["episode_key"].astype(str)).to_numpy(int)
    new = dict(z)
    delta = {}
    seeds = range(len(M.SEEDS))
    with Pool(WORKERS) as pool:
        for v in AFFECTED:
            key = f"fixed__{v}"
            was, now = (pool.map(fixed_seed, [(data, k, v, i) for i in seeds])
                        for data in (OLD, NEW))
            for slot in was[0]:
                a, b = (np.column_stack([r[slot][pos] for r in x]) for x in (was, now))
                close(a, z[f"{slot}__{key}"], 1e-12, f"{k} {v} {slot}")
                new[f"{slot}__{key}"] = b
            close(lat(OLD[k], v)[pos][:, None] - z[f"ms_part1__{key}"], 0, 1e-9, f"{k} {v} latency")
            delta[v] = lat(NEW[k], v) - lat(OLD[k], v)
            for slot in ("ms_full", "ms_part1"):
                new[f"{slot}__{key}"] = z[f"{slot}__{key}"] + delta[v][pos][:, None]
        jobs = [(x, s, k) for s in FIXED for x in (z, new)]
        got = pool.starmap(system_rows, jobs)
    rows = {s: (got[2 * i], got[2 * i + 1]) for i, s in enumerate(FIXED)}
    np.savez_compressed(EXP / d / "10_row_level" / f"probs_{k}.npz", **new)

    by_system = lambda r: r["system"]  # noqa: E731
    pick = lambda what: {s: (a[what], b[what]) for s, (a, b) in rows.items()}  # noqa: E731
    write_rows(f"{d}/01_main_tables/with_sentinel/{k}_MAIN_WITH_SENTINEL.csv", pick("main"),
               by_system, sort="auroc")
    write_rows(f"{d}/01_main_tables/publication/{k}_MAIN.csv", pick("main"), by_system,
               sort="auroc")
    write_rows(f"{d}/03_threshold_and_risk/{k}_STAGE2_EFFECT.csv", pick("stage"), by_system,
               sort="d_auroc")
    write_rows(f"{d}/03_threshold_and_risk/{k}_THRESHOLD_SENSITIVITY.csv",
               {(s, r): (a["rules"][r], b["rules"][r]) for s, (a, b) in rows.items()
                for r in M.RULES}, lambda r: (r["system"], r["rule"]))
    write_rows(f"{d}/03_threshold_and_risk/{k}_RISK_COVERAGE.csv",
               {(s, c): ({"selective_error": e}, {"selective_error": b["risk"][c]})
                for s, (a, b) in rows.items() for c, e in a["risk"].items()},
               lambda r: (r["system"], round(r["coverage"], 6)))

    comp = {}
    for seed in M.SEEDS:
        fold = V.folds_stratified(OLD["A"], seed) if k == "A" else np.zeros(len(OLD["B"]), int)
        for f in sorted(set(fold.tolist())):
            for v in AFFECTED:
                comp[(seed, f, f"fixed::{v}")] = tuple(
                    {"verifier": float(lat(x[k], v)[fold == f].mean())} for x in (OLD, NEW))
    write_rows(f"{d}/02_latency/{k}_LATENCY_COMPONENTS.csv", comp,
               lambda r: (r["seed"], r["rotation"] if k == "A" else 0, r["system"]))
    t = read(BEFORE / f"{d}/02_latency/{k}_LATENCY_BREAKDOWN.csv").set_index("system")
    ups = {}
    for v in AFFECTED:
        s, m = f"fixed::{v}", float(delta[v].mean())
        cols = ["verifier", "end_to_end", "part1_basis", "measured_mean_ms"]
        ups[s] = ({c: t.loc[s, c] for c in cols}, {c: t.loc[s, c] + m for c in cols})
    write_rows(f"{d}/02_latency/{k}_LATENCY_BREAKDOWN.csv", ups, by_system, sort="end_to_end")

    y, g = z["y"].astype(int), z["groups"].astype(str)
    ours = float(z["ms_full__OURS"].mean())
    boot = lambda x: dict(zip(("d_auroc_ours_minus", "ci_lo", "ci_hi"),  # noqa: E731
                              core.paired_cluster_bootstrap(y, z["prob__OURS"],
                                                            x["prob__fixed__hhem"], g, 17,
                                                            draws=M.DRAWS)))
    t = read(BEFORE / f"{d}/01_main_tables/publication/{k}_PAIRED.csv").set_index("system")
    ups = {}
    for v in AFFECTED:
        s = f"fixed::{v}"
        ups[s] = tuple({"d_ms": ours - float(x[f"ms_full__fixed__{v}"].mean())} for x in (z, new))
    ups["fixed::hhem"][0].update(t.loc["fixed::hhem", ["d_auroc_ours_minus", "ci_lo", "ci_hi"]])
    ups["fixed::hhem"][1].update(boot(new))
    for name in (f"with_sentinel/{k}_PAIRED_WITH_SENTINEL.csv", f"publication/{k}_PAIRED.csv"):
        write_rows(f"{d}/01_main_tables/{name}", ups, by_system, sort="d_auroc_ours_minus")


# ------------------------------------------------------------------ Bonferroni table (sig_main.py)
def sig_draws(args):
    y, mats, draws = args
    return [[np.mean([roc_auc_score(y[i], m[i, j]) for j in range(m.shape[1])]) for m in mats]
            for i in draws]


def sig_part(k):
    z = {x: {p: np.load(r / "01_main_experiment/10_row_level" / f"probs_{p}.npz")
             for p in ("A", "B")} for x, r in (("old", BEFORE), ("new", EXP))}
    rng = np.random.default_rng(20260821)
    for p in ("A", "B"):       # the draws of A precede those of B in one random stream
        g = z["old"][p]["groups"].astype(str)
        uniq, inv = np.unique(g, return_inverse=True)
        by = [np.where(inv == i)[0] for i in range(len(uniq))]
        draws = [np.concatenate([by[i] for i in rng.integers(0, len(uniq), len(uniq))])
                 for _ in range(2000)]
        if p == k:
            break
    y = z["old"][k]["y"].astype(int)
    mats = [z["old"][k]["prob__OURS"], z["old"][k]["prob__fixed__hhem"],
            z["new"][k]["prob__fixed__hhem"]]
    with Pool(WORKERS) as pool:
        a = np.array(sum(pool.map(sig_draws, [(y, mats, draws[i::40]) for i in range(40)]), []))
    point = sig_draws((y, mats, [np.arange(len(y))]))[0]

    def row(j):
        d = a[:, 0] - a[:, j]
        lo, hi = np.percentile(d, [2.5, 97.5])
        blo, bhi = np.percentile(d, [100 * 0.05 / 15 / 2, 100 * (1 - 0.05 / 15 / 2)])
        return {"d_auroc": point[0] - point[j], "ci95_lo": lo, "ci95_hi": hi,
                "bonf_lo": blo, "bonf_hi": bhi}
    new = row(2)
    assert new["bonf_lo"] > 0, "HHEM is no longer separable; update the flags by hand"
    write_rows(f"09_live_and_controls/results/{k}_SIGNIFICANCE.csv", {"hhem": (row(1), new)},
               lambda r: r["system"], sort="d_auroc")


# ------------------------------------------------------------------ pooled router, per corpus
def exp2_part(_):
    path = "01_main_experiment/10_row_level/probs_B.npz"
    names = {"cogensumm_test": "CoGenSumm", "frank_test": "FRANK", "ragtruth_test": "RAGTruth",
             "unisumeval_dev": "UniSumEval"}
    sides = []
    for root in (BEFORE, EXP):
        z, side = np.load(root / path), {}
        y, ds = z["y"].astype(int), z["corpus"].astype(str)
        for v in AFFECTED:
            P = z[f"prob__fixed__{v}"]
            au = [roc_auc_score(y, P[:, j]) for j in range(P.shape[1])]
            pc = M._per_corpus(y, P, ds)
            side[f"fixed::{v}"] = {"pooled": np.mean(au), "pooled_sd_seeds": np.std(au),
                                   "macro": pc["macro_auroc"],
                                   "ms": z[f"ms_full__fixed__{v}"].mean(),
                                   **{n: pc[f"auroc__{c}"] for c, n in names.items()}}
        side["Validation-selected fixed"] = {"ms": side["fixed::factcg"]["ms"]}
        sides.append(side)
    write_rows("10_revision_experiments/results/E23_percorpus_frozen_exp2/EXP2_PERCORPUS.csv",
               {s: (sides[0][s], sides[1][s]) for s in sides[0]}, lambda r: r["system"])


# ------------------------------------------------------------------ single-corpus experiments
def percorpus_seed(args):
    k, corpus, seed = args
    trkey, tekey = Q.P.CORPUS_PAIRS[corpus]
    out = {}
    for side, data in (("old", OLD), ("new", NEW)):
        def part(f, keys):
            return f[f.dataset_key.astype(str).isin(keys)].reset_index(drop=True)
        if k == "B":
            fit, val, _ = Q.b_split(part(data["TRAIN"], [trkey]), seed)
            ev = part(data["B"], [tekey])
            sets = [] if fit is None else [(0, fit, val, ev, np.arange(len(ev)))]
            whole = ev
        else:
            whole = part(data["A"], [trkey, tekey])
            fold = V.folds_stratified(whole, seed)
            sets = [(te, whole.loc[np.isin(fold, tr)].reset_index(drop=True),
                     whole.loc[fold == va].reset_index(drop=True),
                     whole.iloc[np.flatnonzero(fold == te)].reset_index(drop=True),
                     np.flatnonzero(fold == te)) for te, va, tr in V.rotations()]
        if not sets:
            return corpus, seed, None
        arms = {a: {c: np.zeros(len(whole)) for c in ("prob", "thr", "ms")}
                for a in FIXED + ["sel::all15"]}
        picks = {}
        for te, fit, val, ev, pos in sets:
            for a, d in arms.items():
                r = (Q.selected_arm(fit, val, ev, list(data["verifiers"])) if a == "sel::all15"
                     else Q.fixed_arm(fit, val, ev, a.split("::")[1], with_stage2_ms=False))
                d["prob"][pos], d["thr"][pos], d["ms"][pos] = r["prob"], r["thr"], r["ms"]
                if a == "sel::all15":
                    picks[te] = {"selected": r["selected"], "val_auroc": r["val_auroc"]}
        y = labels(whole)
        out[side] = ({a: core.metrics(y, d["prob"], d["ms"], threshold=d["thr"])
                      for a, d in arms.items()}, picks)
    return corpus, seed, out


def percorpus_part(k):
    d = "10_revision_experiments/results/E16_percorpus_full_p7"
    jobs = [(k, c, s) for c in Q.P.CORPUS_PAIRS for s in Q.P.SEEDS]
    with Pool(WORKERS) as pool:
        got = [r for r in pool.map(percorpus_seed, jobs, chunksize=1) if r[2]]
    # the published Protocol B latencies include a measured calibration time of about 1e-5 ms
    tol, seeds, picks = (1e-3 if k == "B" else 1e-9), {}, {}
    for c, s, o in got:
        for a in o["old"][0]:
            seeds[(c, a, s)] = tuple({m: o[x][0][a][m] for m in Q.METRICS} for x in ("old", "new"))
        for te in o["old"][1]:
            picks[(c, s, te)] = (o["old"][1][te], o["new"][1][te])
    write_rows(f"{d}/{k}_PER_SEED.csv", seeds, lambda r: (r["corpus"], r["system"], r["seed"]),
               tol=tol)
    write_rows(f"{d}/{k}_PICKS.csv", picks,
               lambda r: (r["corpus"], r["seed"], r["test_fold"] if k == "A" else 0)
               if r["candidates"] == "all15" else None)

    def summary(metrics, sd_of):
        ups = {}
        for (c, a, s) in seeds:
            ups.setdefault((c, a), [[], []])
        for c, s, o in got:
            for a in o["old"][0]:
                for i, x in enumerate(("old", "new")):
                    ups[(c, a)][i].append(o[x][0][a])
        return {key: tuple({**{m: float(np.mean([r[m] for r in rs])) for m in metrics},
                            **{f"{m}_sd": float(np.std([r[m] for r in rs])) for m in sd_of}}
                           for rs in pair) for key, pair in ups.items()}
    where = lambda r: (r["corpus"], r["system"])  # noqa: E731
    write_rows(f"{d}/{k}_PERCORPUS.csv", summary(Q.METRICS, Q.METRICS), where, tol=tol)
    if k == "A":
        return
    # the earlier single-corpus tables hold the same Protocol B runs with other columns
    t = "03_ablation_extended/01_tables"
    full = summary(["auroc", "bacc", "mcc", "ece", "brier", "ms", "p95_ms", "aurc"], ["auroc"])
    write_rows(f"{t}/E1_PERCORPUS.csv", {x: v for x, v in full.items() if x[1] in FIXED}, where,
               tol=tol)
    ms = {c: v for (c, a), v in full.items() if a == "sel::all15"}
    sel = lambda col: {c: tuple({col: x["ms"]} for x in v) for c, v in ms.items()}  # noqa: E731
    write_rows(f"{t}/E1b_PERCORPUS_SELECTED.csv", sel("ms"),
               lambda r: r["corpus"] if r["candidates"] == "all15" else None)
    write_rows(f"{t}/E1_PERCORPUS_FOUR_WAY.csv", sel("sel_all15_ms"), lambda r: r["corpus"])
    write_rows(f"{t}/E1_PERCORPUS_THREE_WAY.csv", sel("val_selected_fixed_ms"),
               lambda r: r["corpus"])


# ------------------------------------------------------------------ fixed verifier at k labels
def x1_row(args):
    row, mixed = args
    trkey, tekey = Q.P.CORPUS_PAIRS[row["corpus"]]
    out = ({}, {})
    for side, data in zip(out, (OLD, NEW)):
        train, test = data["TRAIN"], data["B"].reset_index(drop=True)
        in_c, k, seed = train.dataset_key.astype(str) == trkey, int(row["k"]), int(row["seed"])
        pool = train.loc[in_c]
        rng = np.random.default_rng(seed * 1000 + k)
        take = (pool.sample(k, random_state=int(rng.integers(0, 2 ** 31 - 1))) if k
                else pool.iloc[:0])
        fit_all = pd.concat([train.loc[~in_c], take], ignore_index=True)
        held = V.stratified_group_split(fit_all, seed)
        fit = fit_all.loc[~held].reset_index(drop=True)
        tgt = (test.dataset_key.astype(str) == tekey).to_numpy()
        for arm in ("all", "budget"):
            v = row[f"{arm}_selected"]
            if v not in AFFECTED:
                continue
            p = np.asarray(core.apply_platt(test, core.platt(fit, actions=[v]), actions=[v])[v])
            y, ms = labels(test), lat(test, v)
            if mixed:
                side.update({f"{arm}_auroc": roc_auc_score(y, p), f"{arm}_ms": ms.mean(),
                             f"{arm}_tgt_auroc": roc_auc_score(y[tgt], p[tgt]),
                             f"{arm}_tgt_ms": ms[tgt].mean()})
            else:
                side.update({f"{arm}_auroc": roc_auc_score(y[tgt], p[tgt]),
                             f"{arm}_ms": ms[tgt].mean()})
    return (row["corpus"], row["k"], row["seed"]), out


def x1_part(mixed):
    d, stem = (("mixed_traffic", "X1M") if mixed else ("single_corpus", "X1"))
    name = f"11_label_budget/results/{d}/{stem}_PER_SEED.csv"
    rows = [r for r in read(BEFORE / name).to_dict("records")
            if r["all_selected"] in AFFECTED or r["budget_selected"] in AFFECTED]
    with Pool(WORKERS) as pool:
        ups = dict(pool.map(x1_row, [(r, mixed) for r in rows]))
    write_rows(name, ups, lambda r: (r["corpus"], r["k"], r["seed"]))
    for root, check in ((BEFORE, True), (EXP, False)):
        ps = read(root / name)
        num = [c for c in ps.columns if c.endswith(("_auroc", "_ms")) or c == "n_budget"]
        agg = ps.groupby(["corpus", "frac", "k"])[num].agg(["mean", "std"]).reset_index()
        agg.columns = ["_".join(c).rstrip("_") for c in agg.columns]
        target = name.replace("PER_SEED", "SUMMARY")
        if check:
            pub = read(BEFORE / target)
            assert list(pub.columns) == list(agg.columns)
            close(agg.iloc[:, 1:].to_numpy(float), pub.iloc[:, 1:].to_numpy(float), 1e-9, target)
        else:
            agg.to_csv(EXP / target, index=False)
            print("wrote", target, flush=True)


if __name__ == "__main__":
    kind, _, k = PART.partition("_")
    {"main": main_part, "sig": sig_part, "percorpus": percorpus_part, "exp2": exp2_part,
     "x1": lambda _: x1_part(False), "x1m": lambda _: x1_part(True)}[kind](k)
    print("DONE", PART, flush=True)
