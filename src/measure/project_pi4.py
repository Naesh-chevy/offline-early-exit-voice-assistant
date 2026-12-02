"""PROJECTED Raspberry Pi 4 numbers, for planning before (and checking after) the real Pi runs.

How it works:
  1. MACs of every encoder segment, counted from the architecture in configs/train_encoder.yaml at our 4 s input.
     The same formula at 30 s gives 18.47 GMAC, which matches the QUADS paper's 18.48 GMAC for Whisper tiny on FSC.
  2. Pi 4 time = MACs / published Pi 4 throughput (configs/projection_pi4.yaml), int8 divided by the int8 speedup.
  3. Early exit mean cost uses the real exit counts from a bench_exits run (laptop is fine, the decisions are the same
     model; int8 kernels can differ slightly between CPUs, so check it again on the Pi).
  4. Features and the wake word are scaled from the laptop bench by a laptop -> Pi 4 factor.

Output: results_147_0/pi4_projected.csv (the 147_0 suffix marks projected / placeholder data, kept out of
results/). Every row says PROJECTED_NOT_MEASURED until --measured adds the real Pi number next to it.
After the Pi runs, --measured results/ adds the real Pi 4 numbers (rows with target pi4) next to each projection.

usage:
  python -m src.measure.project_pi4 --laptop_exits results/<stamp>_laptop_bench_exits_lam10/bench_exits_summary.csv
  python -m src.measure.project_pi4 --laptop_exits ... --measured results
"""
import argparse
import csv
import glob
import math
import re
from pathlib import Path

import yaml

from src.measure.common import git_hash


def encoder_macs(enc_cfg: dict, seconds: float | None = None) -> dict:
    """Multiply-accumulates per segment. Linear layers, convs and the two attention matmuls; norms and softmax are
    tiny next to these and left out. Exit heads (pool + small MLP) are under 0.5 MMAC, also left out."""
    s, a = enc_cfg["student"], enc_cfg["audio"]
    d, ffn, n_mels = s["d_model"], s["ffn"], a["n_mels"]
    frames = int((seconds or a["window_s"]) * a["sample_rate"] / a["hop"])
    t = frames // 2                                   # conv2 has stride 2
    conv = n_mels * d * 3 * frames + d * d * 3 * t
    layer = 4 * d * d * t + 2 * t * t * d + 2 * d * ffn * t
    return {"frontend": conv, "layer": layer, "frames": frames, "positions": t,
            "seg1": conv + 2 * layer, "seg2": layer, "seg3": layer, "full": conv + s["n_layers"] * layer}


def rng3(lo: float, hi: float) -> tuple:
    return lo, math.sqrt(lo * hi), hi


def read_csv(path: str) -> list:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def laptop_bench(results: str, name: str) -> float | None:
    """Median p50_ms over the laptop sessions of one model (laptop_bench_<name>_s*)."""
    vals = [float(r["p50_ms"]) for p in glob.glob(f"{results}/*_laptop_bench_{name}_s*/bench.csv")
            for r in read_csv(p)]
    return sorted(vals)[len(vals) // 2] if vals else None


def project(enc_cfg, proj, exits_summary, results) -> list:
    m = encoder_macs(enc_cfg)
    fp = rng3(proj["fp32_gmacs_per_s"]["low"], proj["fp32_gmacs_per_s"]["high"])
    sp = rng3(proj["int8_speedup"]["low"], proj["int8_speedup"]["high"])
    small = rng3(proj["laptop_to_pi4_small_ops_factor"]["low"], proj["laptop_to_pi4_small_ops_factor"]["high"])

    def fp32_ms(macs):   # slow end = low throughput
        return tuple(macs / 1e9 / g * 1000 for g in reversed(fp))

    def int8_ms(macs):   # slow end = low throughput and no int8 gain
        return tuple(macs / 1e9 / g / s * 1000 for g, s in zip(reversed(fp), reversed(sp)))

    rows = []

    def add(item, vals, unit, basis, macs=""):
        lo, mid, hi = sorted(vals)[0], sorted(vals)[1], sorted(vals)[2]
        rows.append({"item": item, "macs_m": round(macs / 1e6, 1) if macs != "" else "",
                     "projected_low": round(lo, 2), "projected_central": round(mid, 2),
                     "projected_high": round(hi, 2), "unit": unit, "basis": basis,
                     "status": "PROJECTED_NOT_MEASURED"})

    add("naive_fp32 encoder (also quads_*bit_fp32, same graph)", fp32_ms(m["full"]), "ms", "MACs / fp32 GMAC/s", m["full"])
    add("pessimistic naive_fp32 (sherpa whisper rate)", (m["full"] / 1e9 / proj["pessimistic_gmacs_per_s"] * 1000,) * 3,
        "ms", "MACs / 2.1 GMAC/s, worst case", m["full"])
    for k in ("seg1", "seg2", "seg3"):
        add(f"{k}_int8", int8_ms(m[k]), "ms", "MACs / fp32 GMAC/s / int8 speedup", m[k])
    add("full_encoder_int8 (seg1+seg2+seg3)", int8_ms(m["full"]), "ms", "sum of segments", m["full"])

    for r in exits_summary:
        if r["system"] != "early_exit_reject":
            continue
        n = int(r["n_clips"])
        e1, e2, e3 = int(r["exit1"]), int(r["exit2"]), int(r["exit3"])
        # exit1 runs seg1, exit2 runs seg1+seg2, exit3 runs all three
        mean = (e1 * m["seg1"] + e2 * (m["seg1"] + m["seg2"]) + e3 * m["full"]) / n
        add(f"early_exit_int8 mean per clip ({r['seg_dir']}, exits {e1}/{e2}/{e3})", int8_ms(mean), "ms",
            "exit counts from laptop bench_exits x segment cost", mean)

    for name, label in (("wakeword_int8", "wake word int8 (1 s window)"),):
        lap = laptop_bench(results, name)
        if lap is not None:
            add(label, tuple(lap * f for f in small), "ms", f"laptop p50 {lap:.3f} ms x laptop->pi4 factor")
    feats = [float(r["feat_p50_ms"]) for r in exits_summary if r.get("feat_p50_ms")]
    if feats:
        add("log mel features (4 s clip, numpy)", tuple(feats[0] * f for f in small), "ms",
            f"laptop p50 {feats[0]:.2f} ms x laptop->pi4 factor")
    return rows


def attach_measured(rows: list, results: str) -> None:
    """Put real Pi 4 numbers (CSV rows with target pi4) next to the projections. Missing = 'not measured'."""
    pi_bench = {}
    for p in glob.glob(f"{results}/*/bench.csv"):
        for r in read_csv(p):
            if r.get("target") == "pi4":   # run name pi4_bench_<model>_s<k> (run_suite.sh) -> <model>
                name = re.sub(r"_s\d+$", "", re.sub(r"^.*?bench_", "", r["model"]))
                pi_bench.setdefault(name, []).append(float(r["p50_ms"]))
    pi_exits = {}
    for p in glob.glob(f"{results}/*/bench_exits_summary.csv"):
        for r in read_csv(p):
            if r.get("target") == "pi4":
                pi_exits[(r["system"], r["seg_dir"])] = float(r["enc_mean_ms"])

    def med(v):
        return sorted(v)[len(v) // 2]

    for row in rows:
        it, val = row["item"], None
        if it.startswith("naive_fp32") and "naive_fp32" in pi_bench:
            val = med(pi_bench["naive_fp32"])
        elif it.startswith("seg") and f"lam10_{it[:4]}_int8" in pi_bench:
            val = med(pi_bench[f"lam10_{it[:4]}_int8"])
        elif it.startswith("wake word") and "wakeword_int8" in pi_bench:
            val = med(pi_bench["wakeword_int8"])
        elif it.startswith("early_exit_int8"):
            seg = it.split("(")[1].split(",")[0]
            val = pi_exits.get(("early_exit_reject", seg))
        elif it.startswith("full_encoder_int8"):
            val = pi_exits.get(("full_encoder_reject", "export/lam10"))
        row["measured_pi4"] = round(val, 2) if val is not None else "not measured"
        row["measured_over_central"] = round(val / row["projected_central"], 2) if val is not None else ""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--enc_cfg", default="configs/train_encoder.yaml")
    ap.add_argument("--proj_cfg", default="configs/projection_pi4.yaml")
    ap.add_argument("--laptop_exits", nargs="+", required=True, help="bench_exits_summary.csv files from the laptop")
    ap.add_argument("--results", default="results")
    ap.add_argument("--measured", default=None, help="results dir to pull real pi4 numbers from")
    ap.add_argument("--out", default="results_147_0/pi4_projected.csv")
    args = ap.parse_args()
    enc_cfg = yaml.safe_load(open(args.enc_cfg))
    proj = yaml.safe_load(open(args.proj_cfg))
    summary = [r for p in args.laptop_exits for r in read_csv(p)]
    rows = project(enc_cfg, proj, summary, args.results)
    if args.measured:
        attach_measured(rows, args.measured)
    for r in rows:
        r["git_hash"] = git_hash()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    m30 = encoder_macs(enc_cfg, 30)["full"] / 1e9
    print(f"check: full encoder at 30 s = {m30:.2f} GMAC (QUADS paper: 18.48)")
    for r in rows:
        print(f"{r['item'][:60]:60s} {r['projected_low']:>9} {r['projected_central']:>9} {r['projected_high']:>9} {r['unit']}"
              + (f"   measured {r['measured_pi4']}" if "measured_pi4" in r else ""))
    print("wrote", out, "(PROJECTED, not measured)")
