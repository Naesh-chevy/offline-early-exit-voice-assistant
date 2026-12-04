"""Real early exit measurement (TEAM_TASKS A5.3): for N real clips, run the segmented int8 encoder with the policy and
record which exit decided, the encoder time per clip and whether the command was right.

Three systems, same clips, same features:
  early_exit_reject    thresholds from configs/train_encoder.yaml (policy), stops at the first ACT or REJECT
  full_encoder_reject  same segments, exits 1 and 2 switched off, so all 3 segments always run
  naive_fp32           export/naive_fp32.tflite, no exits, no reject

Writes results/<stamp>_<run_name>/bench_exits_clips.csv (one row per clip and system) and
bench_exits_summary.csv (one row per system). Every row has the git hash and device info.

usage:
  python -m src.measure.bench_exits --seg_dir export/lam10 --run_name bench_exits_lam10
  python -m src.measure.bench_exits --seg_dir export/lam5 --run_name bench_exits_lam5
  laptop dry run: add --device_cfg configs/device_laptop.yaml
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import yaml

from src.audio.features import clip_features, load_wav
from src.audio.labels import load_label_maps
from src.encoder.decisions import ACT
from src.encoder.policy import run_policy
from src.measure.common import new_run_dir, pin_threads, write_csv
from src.measure.latency import measure_latency
from src.runtime.segmented import SegmentedEncoder
from src.runtime.tflite_runner import Segment

OFF = 1.01   # a probability can never reach this, so that exit never acts or rejects


def read_manifest(path: str) -> list:
    """utf-8 first; the fsc_test_200 manifest in the v0.1 release was written on windows (cp1252)."""
    for enc in ("utf-8-sig", "cp1252"):
        try:
            with open(path, newline="", encoding=enc) as f:
                return list(csv.DictReader(f))
        except UnicodeDecodeError:
            continue
    raise ValueError(f"cannot read {path} as utf-8 or cp1252")


def systems(pol: dict) -> dict:
    """name -> (act thresholds, reject thresholds). Only the last exit decides in the full encoder system."""
    at, rt = pol["act_thresh"], pol["reject_thresh"]
    n = len(at)
    return {"early_exit_reject": (at, rt),
            "full_encoder_reject": ([OFF] * (n - 1) + [at[-1]], [OFF] * (n - 1) + [rt[-1]])}


def run(args) -> tuple:
    dev = yaml.safe_load(open(args.device_cfg))
    enc_cfg = yaml.safe_load(open(args.enc_cfg))
    a, pol = enc_cfg["audio"], enc_cfg["policy"]
    n_threads = dev["n_threads"]
    pin_threads(n_threads)
    labels = load_label_maps(args.labels)
    root = Path(args.manifest).parent
    rows = read_manifest(args.manifest)[:args.n] if args.n else read_manifest(args.manifest)

    seg_paths = [f"{args.seg_dir}/seg{i}_int8.tflite" for i in (1, 2, 3)]
    enc = SegmentedEncoder(seg_paths, n_threads)
    naive = Segment(args.naive, n_threads=n_threads)

    clip_rows = []
    for i, r in enumerate(rows):
        wave = load_wav(str(root / r["path"]))
        mel = clip_features(wave, a["window_s"], a["n_mels"], a["n_fft"], a["hop"], a["sample_rate"])
        feat = measure_latency(lambda: clip_features(wave, a["window_s"], a["n_mels"], a["n_fft"], a["hop"],
                                                     a["sample_rate"]), args.warmup, args.runs)
        y = (labels["action"][r["action"]], labels["object"][r["object"]], labels["location"][r["location"]])
        base = {"clip": i, "path": r["path"], "text": r.get("text", ""), "feat_ms": feat["p50_ms"]}

        for name, (at, rt) in systems(pol).items():
            def once():
                enc.start(mel)
                return run_policy(enc.exit_fn, at, rt)
            res = once()                                   # the decision (the same on every run)
            lat = measure_latency(once, args.warmup, args.runs)
            acted = res.decision == ACT
            right = acted and (res.action, res.obj, res.location) == y
            clip_rows.append({**base, "system": name, "seg_dir": args.seg_dir, "exit": res.exit_idx + 1,
                              "decision": "act" if acted else "reject", "correct": int(right),
                              "wrong_action": int(acted and not right), "p_act": round(res.p_act, 4),
                              "encoder_ms": lat["p50_ms"]})

        x = mel.T[None].astype(np.float32)
        outs = naive.run(x)
        by_size = {o.shape[-1]: int(o.argmax()) for o in outs}   # heads have 6, 14 and 4 classes
        pred = (by_size[len(labels["action"])], by_size[len(labels["object"])], by_size[len(labels["location"])])
        lat = measure_latency(lambda: naive.run(x), args.warmup, args.runs)
        clip_rows.append({**base, "system": "naive_fp32", "seg_dir": "", "exit": 3, "decision": "act",
                          "correct": int(pred == y), "wrong_action": int(pred != y), "p_act": "",
                          "encoder_ms": lat["p50_ms"]})
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(rows)} clips")
    return clip_rows, summarize(clip_rows), dev["target"]


def summarize(clip_rows: list) -> list:
    out = []
    for name in dict.fromkeys(r["system"] for r in clip_rows):
        rs = [r for r in clip_rows if r["system"] == name]
        ms = np.array([r["encoder_ms"] for r in rs])
        ex = np.array([r["exit"] for r in rs])
        n = len(rs)
        out.append({"system": name, "seg_dir": rs[0]["seg_dir"], "n_clips": n,
                    "wrong_action_rate": sum(r["wrong_action"] for r in rs) / n,
                    "reject_rate": sum(r["decision"] == "reject" for r in rs) / n,
                    "acc_when_acted": sum(r["correct"] for r in rs) / max(1, sum(r["decision"] == "act" for r in rs)),
                    "mean_exit": float(ex.mean()), "exit1": int((ex == 1).sum()), "exit2": int((ex == 2).sum()),
                    "exit3": int((ex == 3).sum()), "enc_mean_ms": float(ms.mean()),
                    "enc_p50_ms": float(np.percentile(ms, 50)), "enc_p90_ms": float(np.percentile(ms, 90)),
                    "feat_p50_ms": float(np.median([r["feat_ms"] for r in rs]))})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg_dir", default="export/lam10")
    ap.add_argument("--naive", default="export/naive_fp32.tflite")
    ap.add_argument("--manifest", default="data/own/fsc_test_200/manifest.csv")
    ap.add_argument("--labels", default="data/prepared/fsc_labels.json")
    ap.add_argument("--enc_cfg", default="configs/train_encoder.yaml")
    ap.add_argument("--device_cfg", default="configs/device.yaml")
    ap.add_argument("--eval_cfg", default="configs/eval.yaml")
    ap.add_argument("--run_name", default="bench_exits")
    ap.add_argument("--n", type=int, default=0, help="first n clips only, 0 = all")
    ap.add_argument("--warmup", type=int, default=2, help="untimed runs per clip")
    ap.add_argument("--runs", type=int, default=5, help="timed runs per clip, the clip time is their median")
    args = ap.parse_args()
    clips, summary, target = run(args)
    out = new_run_dir(args.run_name, yaml.safe_load(open(args.eval_cfg))["results_dir"])
    write_csv(out / "bench_exits_clips.csv", clips, target)
    write_csv(out / "bench_exits_summary.csv", summary, target)
    for s in summary:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()})
    print("wrote", out)
