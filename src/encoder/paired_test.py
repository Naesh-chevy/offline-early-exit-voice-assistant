"""Paired comparison of two systems on the same clips, from per_clip.csv files written by src/encoder/eval_exits.py.

usage: python -m src.encoder.paired_test --a results/X/per_clip.csv --a_where lambda=10 policy=early_reject \
           --b_where lambda=10 policy=full_reject --lam 10 --name early_vs_full
       python -m src.encoder.paired_test --a results/X/per_clip.csv --a_where lambda=10 policy=early_reject \
           --b results/Y/per_clip.csv --b_where lambda=10 policy=early_reject --lam 10 --name distill_vs_nodistill
--b defaults to the --a file. Each side must give one row per clip (add split= or precision= if it does not),
and both sides must cover the same clips (matched by path). Differences are always b minus a.
"""
import argparse
import csv
import math

import numpy as np

from src.measure.common import new_run_dir, write_csv

METRICS = ["wrong", "reject", "exit", "cost"]
BINARY = ["wrong", "reject"]      # mcnemar only makes sense for yes/no per clip


def load_side(path: str, where: list) -> dict:
    """path -> per clip row, keeping only rows where every key=value in where matches."""
    conds = [w.split("=", 1) for w in where]
    out = {}
    # errors=replace: write_csv uses the os default encoding, so a windows file can be cp1252
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        rd = csv.DictReader(f)
        bad = [k for k, _ in conds if k not in rd.fieldnames]
        if bad:
            raise ValueError(f"{path} has no column {bad}, columns are {rd.fieldnames}")
        for r in rd:
            if all(r[k] == v for k, v in conds):
                if r["path"] in out:
                    raise ValueError(f"{r['path']} matches twice in {path}, add more where keys (split, precision, policy)")
                out[r["path"]] = r
    if not out:
        raise ValueError(f"no rows in {path} match {where}")
    return out


def flags(r: dict, lam: float) -> dict:
    # wrong = acted on the wrong intent, same definition as false_action_rate in policy.py
    acted = r["decision"] == "act"
    wrong = int(acted and r["intent_correct"] == "0")
    reject = int(not acted)
    return {"wrong": wrong, "reject": reject, "exit": int(r["exit"]), "cost": lam * wrong + reject}


def mcnemar(a: np.ndarray, b: np.ndarray) -> tuple:
    """Exact McNemar test on two 0/1 arrays. Only the clips where a and b disagree count.

    Under "no difference" each disagreement is a coin flip, so it is a two sided binomial test with p = 0.5.
    """
    n_a = int(((a == 1) & (b == 0)).sum())     # only a has the event (for wrong: a was wrong, b was not)
    n_b = int(((a == 0) & (b == 1)).sum())
    n = n_a + n_b
    if n == 0:
        return n_a, n_b, 1.0
    tail = sum(math.comb(n, i) for i in range(min(n_a, n_b) + 1)) / 2 ** n    # exact ints, no scipy needed
    return n_a, n_b, min(1.0, 2 * tail)


def bootstrap_ci(d: np.ndarray, n_boot: int, seed: int) -> tuple:
    """95% CI of mean(d). Resample clips with replacement; d is b minus a per clip, so the pairing is kept."""
    rng = np.random.default_rng(seed)
    n = len(d)
    means = np.empty(n_boot)
    for i in range(0, n_boot, 500):      # chunks so the index matrix stays small
        idx = rng.integers(0, n, size=(min(500, n_boot - i), n))
        means[i:i + len(idx)] = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def compare(a: dict, b: dict, lam: float, n_boot: int = 10000, seed: int = 0) -> list:
    """One row per metric: rate of a, rate of b, b minus a with a bootstrap CI, and mcnemar for the yes/no ones."""
    if set(a) != set(b):
        raise ValueError(f"the two sides cover different clips ({len(a)} vs {len(b)}, {len(set(a) ^ set(b))} differ)")
    keys = sorted(a)
    fa = [flags(a[k], lam) for k in keys]
    fb = [flags(b[k], lam) for k in keys]
    rows = []
    for m in METRICS:
        xa = np.array([f[m] for f in fa], dtype=float)
        xb = np.array([f[m] for f in fb], dtype=float)
        lo, hi = bootstrap_ci(xb - xa, n_boot, seed)
        r = {"metric": m, "n_clips": len(keys), "a": xa.mean(), "b": xb.mean(), "diff_b_minus_a": xb.mean() - xa.mean(),
             "ci_lo": lo, "ci_hi": hi, "only_a": "", "only_b": "", "mcnemar_p": ""}
        if m in BINARY:
            r["only_a"], r["only_b"], r["mcnemar_p"] = mcnemar(xa, xb)
        rows.append(r)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="per_clip.csv for system a")
    ap.add_argument("--a_where", nargs="+", default=[], help="key=value filters, e.g. lambda=10 policy=early_reject")
    ap.add_argument("--b", default=None, help="per_clip.csv for system b (default: same file as --a)")
    ap.add_argument("--b_where", nargs="+", default=[])
    ap.add_argument("--lam", type=float, required=True, help="lambda for the cost metric (lam * wrong + reject)")
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="ab", help="goes in the results folder name")
    args = ap.parse_args(argv)
    b_file = args.b or args.a
    rows = compare(load_side(args.a, args.a_where), load_side(b_file, args.b_where), args.lam, args.n_boot, args.seed)
    print(f"a = {args.a} {args.a_where}\nb = {b_file} {args.b_where}\ndifferences are b minus a, 95% bootstrap CI")
    for r in rows:
        p = f"  mcnemar only_a={r['only_a']} only_b={r['only_b']} p={r['mcnemar_p']:.3g}" if r["metric"] in BINARY else ""
        print(f"{r['metric']:7s} a={r['a']:.4f} b={r['b']:.4f} diff={r['diff_b_minus_a']:+.4f} "
              f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]{p}")
    out_dir = new_run_dir(f"paired_{args.name}")
    info = {"a_file": args.a, "a_where": " ".join(args.a_where), "b_file": b_file, "b_where": " ".join(args.b_where),
            "lam": args.lam, "n_boot": args.n_boot, "seed": args.seed}
    write_csv(out_dir / "paired.csv", [{**r, **info} for r in rows])
    print("wrote", out_dir)
    return out_dir


if __name__ == "__main__":
    main()
