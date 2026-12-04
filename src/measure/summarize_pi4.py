"""Measured Raspberry Pi 4B numbers in one table, built only from the bench CSVs in results/ (never typed by hand).

Inputs (written by src/measure/run_suite.sh on the Pi, rows with target=pi4):
  results/<stamp>_pi4_bench_<model>_s<k>/bench.csv          bench.py, 3 sessions per model
  results/<stamp>_pi4_bench_exits_lam<L>/bench_exits_*.csv   bench_exits.py on the 200 FSC test clips
The laptop runs of the same suite (target=laptop) are put next to them for comparison.

For the encoder rows it also gives the MACs (counted from configs/train_encoder.yaml at our 4 s input; the same formula
at 30 s gives 18.47 GMAC, the QUADS paper reports 18.48) and the throughput the Pi really reached (MACs / p50).

usage:  python -m src.measure.summarize_pi4            -> results/pi4_summary.csv, results/pi4_exits_summary.csv
"""
import argparse
import csv
import glob
import re
import statistics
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


def read_csv(path: str) -> list:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def model_name(run: str) -> str:
    """pi4_bench_lam10_seg1_int8_s2 -> lam10_seg1_int8"""
    return re.sub(r"_s\d+$", "", re.sub(r"^.*?bench_", "", run))


def bench_rows(results: str, target: str) -> dict:
    out = {}
    for p in sorted(glob.glob(f"{results}/*/bench.csv")):
        for r in read_csv(p):
            if r.get("target") == target and "_bench_" in r["model"]:
                out.setdefault(model_name(r["model"]), []).append(r)
    return out


def summarize(results: str, enc_cfg: dict) -> tuple[list, list]:
    m = encoder_macs(enc_cfg)
    macs = {"naive_fp32": m["full"], "quads_8bit_fp32": m["full"], "quads_4bit_fp32": m["full"]}
    for lam in ("lam1", "lam2", "lam5", "lam10"):
        for k in ("seg1", "seg2", "seg3"):
            macs[f"{lam}_{k}_int8"] = m[k]
    pi, lap = bench_rows(results, "pi4"), bench_rows(results, "laptop")
    rows = []
    for name, rs in pi.items():
        p50s = [float(r["p50_ms"]) for r in rs]
        p50 = statistics.median(p50s)
        lap_p50 = statistics.median([float(r["p50_ms"]) for r in lap[name]]) if name in lap else None
        mac = macs.get(name)
        rows.append({
            "model": name, "sessions": len(rs),
            "p50_ms": round(p50, 2), "p50_min_ms": round(min(p50s), 2), "p50_max_ms": round(max(p50s), 2),
            "p90_ms": round(statistics.median(float(r["p90_ms"]) for r in rs), 2),
            "p99_ms": round(max(float(r["p99_ms"]) for r in rs), 2),
            "peak_rss_mb": round(max(float(r["peak_rss_mb"]) for r in rs), 1),
            "macs_m": round(mac / 1e6, 1) if mac else "",
            "gmac_per_s": round(mac / 1e9 / (p50 / 1000), 2) if mac else "",
            "laptop_p50_ms": round(lap_p50, 2) if lap_p50 else "",
            "pi4_over_laptop": round(p50 / lap_p50, 1) if lap_p50 else "",
            "max_temp_c": max(float(r["temp_c"]) for r in rs if r["temp_c"] not in ("", "None")),
            "governor": "/".join(sorted({r["governor"] for r in rs})),
            "energy": rs[0]["energy_mj"], "source_git_hash": rs[0]["git_hash"],
        })
    order = ["naive_fp32", "quads_8bit_fp32", "wakeword_int8"]
    rows.sort(key=lambda r: (order.index(r["model"]) if r["model"] in order else len(order), r["model"]))

    exits = []
    for p in sorted(glob.glob(f"{results}/*/bench_exits_summary.csv")):
        for r in read_csv(p):
            if r.get("target") != "pi4":
                continue
            lap_rows = [x for q in glob.glob(f"{results}/*_laptop_bench_exits_*/bench_exits_summary.csv")
                        for x in read_csv(q) if x["system"] == r["system"] and x["seg_dir"] == r["seg_dir"]]
            enc = float(r["enc_mean_ms"])
            exits.append({
                "system": r["system"], "seg_dir": r["seg_dir"] or "export/naive_fp32.tflite",
                "n_clips": r["n_clips"], "wrong_action_rate": r["wrong_action_rate"], "reject_rate": r["reject_rate"],
                "acc_when_acted": r["acc_when_acted"], "mean_exit": r["mean_exit"],
                "exit_counts": f"{r['exit1']}/{r['exit2']}/{r['exit3']}",
                "enc_mean_ms": round(enc, 2), "enc_p50_ms": round(float(r["enc_p50_ms"]), 2),
                "enc_p90_ms": round(float(r["enc_p90_ms"]), 2), "feat_p50_ms": round(float(r["feat_p50_ms"]), 2),
                "laptop_enc_mean_ms": round(float(lap_rows[0]["enc_mean_ms"]), 2) if lap_rows else "",
                "laptop_wrong_action_rate": lap_rows[0]["wrong_action_rate"] if lap_rows else "",
                "max_temp_c": r["temp_c"], "governor": r["governor"], "source_git_hash": r["git_hash"],
            })
    return rows, exits


def write(rows: list, path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--enc_cfg", default="configs/train_encoder.yaml")
    args = ap.parse_args()
    rows, exits = summarize(args.results, yaml.safe_load(open(args.enc_cfg)))
    if not rows:
        raise SystemExit("no pi4 bench.csv found; run bash src/measure/run_suite.sh pi4 configs/device.yaml on the Pi")
    h = git_hash()
    for r in rows + exits:
        r["summary_git_hash"] = h
    write(rows, Path(args.results) / "pi4_summary.csv")
    print(f"{'model':22s} {'p50 ms':>8} {'range':>15} {'p99':>8} {'RSS MB':>7} {'GMAC/s':>7} {'x laptop':>8}")
    for r in rows:
        print(f"{r['model']:22s} {r['p50_ms']:>8} {str(r['p50_min_ms']) + '-' + str(r['p50_max_ms']):>15} "
              f"{r['p99_ms']:>8} {r['peak_rss_mb']:>7} {r['gmac_per_s']:>7} {r['pi4_over_laptop']:>8}")
    if exits:
        write(exits, Path(args.results) / "pi4_exits_summary.csv")
        for r in exits:
            print(f"{r['system']:20s} {r['seg_dir']:26s} wrong {r['wrong_action_rate']} reject {r['reject_rate']} "
                  f"exits {r['exit_counts']} enc mean {r['enc_mean_ms']} ms (laptop {r['laptop_enc_mean_ms']})")
    print("wrote", Path(args.results) / "pi4_summary.csv", "and pi4_exits_summary.csv" if exits else "")
