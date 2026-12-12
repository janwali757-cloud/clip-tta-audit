"""Recompute the main statistics of the paper from results/MASTER_RAW_RESULTS.json.

Usage (from the repository root):
    python analysis/reproduce_statistics.py

Only the Python standard library is needed.
"""
import json
import os
import statistics as st
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "..", "results", "MASTER_RAW_RESULTS.json")

# two-sided 95 % t critical values for n - 1 degrees of freedom
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}

# zero-shot CLIP ViT-B/16 (R1, seed 1) and LMR reset values of the LMR paper
ZS = {"cifar10_c": 61.17, "cifar100_c": 35.77}
LMR_RESET_PAPER = {"cifar10_c": 77.91, "cifar100_c": 53.29}
DS = ["cifar10_c", "cifar100_c"]
SET = ["continual", "mixed_domains"]


def ci(diffs):
    n = len(diffs)
    m = st.mean(diffs)
    if n < 2:
        return m, None, None
    h = T95[n - 1] * st.stdev(diffs) / n ** 0.5
    return m, m - h, m + h


def fmt(m, lo, hi):
    if lo is None:
        return f"{m:+.2f}"
    return f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def main():
    d = json.load(open(PATH))
    runs = d["runs"]
    print(f"runs in file: {len(runs)} "
          f"(first executions {sum(1 for r in runs if r.get('execution', 1) == 1)}, "
          f"second executions {sum(1 for r in runs if r.get('execution', 1) == 2)})")

    # ---- S1 per-seed table (seed 1 from earlier rounds, see analysis.S1_exact.seed1_sources)
    per_seed = {k: {int(s): v for s, v in vals.items()}
                for k, vals in d["analysis"]["S1_exact"]["per_seed"].items()}

    # check seeds 2-5 against the raw S1 runs (first executions only)
    raw = {}
    for r in runs:
        if r["stage"] == "S1" and r.get("execution", 1) == 1:
            raw[(r["ds"], r["method"], r["setting"], r["seed"])] = r["mean"]
    bad = 0
    for k, vals in per_seed.items():
        ds, meth, sett = k.split("|")
        for s, v in vals.items():
            if (ds, meth, sett, s) in raw and abs(raw[(ds, meth, sett, s)] - v) > 0.006:
                bad += 1
                print("MISMATCH", k, s, v, raw[(ds, meth, sett, s)])
    print(f"S1 per-seed values checked against raw runs: {'OK' if bad == 0 else str(bad) + ' mismatches'}\n")

    print("Table: S1, mean +- sd over seeds, (seeds below zero-shot / n)")
    for ds in DS:
        print(f"  {ds} (zero-shot {ZS[ds]:.2f})")
        for meth in ["lmr", "lmr_p", "ss_lmr", "roid64", "batclip", "lmr_b"]:
            row = []
            for sett in SET:
                v = list(per_seed.get(f"{ds}|{meth}|{sett}", {}).values())
                if not v:
                    row.append("-")
                    continue
                sd = f"{st.stdev(v):.2f}" if len(v) > 1 else "n/a"
                below = sum(x < ZS[ds] for x in v)
                row.append(f"{st.mean(v):6.2f} +- {sd:>5} ({below}/{len(v)})")
            print(f"    {meth:8s} continual {row[0]:26s} mixed {row[1]}")
    print()

    def paired(ds, a, b, sett):
        A = per_seed[f"{ds}|{a}|{sett}"]
        B = per_seed[f"{ds}|{b}|{sett}"]
        seeds = sorted(set(A) & set(B))
        return [A[s] - B[s] for s in seeds]

    print("H2: LMR+P - LMR (paired over seeds, 95 % t-CI)")
    for ds in DS:
        G = LMR_RESET_PAPER[ds] - st.mean(per_seed[f"{ds}|lmr|continual"].values())
        c = ci(paired(ds, "lmr_p", "lmr", "continual"))
        m = ci(paired(ds, "lmr_p", "lmr", "mixed_domains"))
        ok = c[0] >= 0.6 * G and m[0] >= 10 and c[1] > 0 and m[1] > 0
        print(f"  {ds}: G {G:.2f}, 0.6G {0.6 * G:.2f} | continual {fmt(*c)} | "
              f"mixed {fmt(*m)} -> {'PASS' if ok else 'FAIL'}")
    print()

    print("H4: SS-LMR - ROID64 (paired over seeds, 95 % t-CI)")
    cells = []
    for ds in DS:
        for sett in SET:
            diffs = paired(ds, "ss_lmr", "roid64", sett)
            cells.append(diffs)
            print(f"  {ds} {sett:14s} {fmt(*ci(diffs))}")
    four = [st.mean(x) for x in zip(*cells)]
    m4 = ci(four)
    comparable = m4[1] >= -2 and m4[2] <= 2
    print(f"  4-cell mean {fmt(*m4)} -> {'COMPARABLE' if comparable else 'not comparable'} "
          f"(rule: CI inside [-2, +2])\n")

    print("Run-to-run variation: second executions (same code and seed)")
    first = {}
    for r in runs:
        if r.get("execution", 1) == 1:
            first.setdefault((r["notebook"], r["ds"], r["setting"], r["method"], r["seed"]), r["mean"])
    rows = []
    for r in runs:
        if r.get("execution", 1) == 2:
            key = (r["ds"], r["setting"], r["method"], r["seed"])
            cand = [v for k, v in first.items() if k[1:] == key]
            if cand:
                rows.append((abs(r["mean"] - cand[0]), key, cand[0], r["mean"]))
    for diff, key, a, b in sorted(rows, reverse=True):
        print(f"  {key[0]:10s} {key[1]:14s} {key[2]:8s} seed {key[3]}: "
              f"{a:6.2f} -> {b:6.2f} (|diff| {diff:5.2f})")
    print("\nOther stages (S2-S8): see analysis.*_status and analysis.hypotheses in the JSON.")


if __name__ == "__main__":
    main()
