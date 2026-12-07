"""Threshold sweep, reject vs no reject, early exit vs full encoder, and the int8 check on real audio.

usage: python -m src.encoder.eval_exits --lams 1 2 5 10 --int8 5 10
       python -m src.encoder.eval_exits --lams 10 --int8 10 --splits valid test own     # also our own voices
       python -m src.encoder.eval_exits --lams 10 --int8_only --splits own               # own voices, int8 only
Thresholds are picked on valid, then the same thresholds are reported on test (never tuned on test).
The pick minimizes lam * wrong + reject + compute_cost * (mean_exit - 1); --compute_cost 0 gives the old pick.
Without valid in --splits the deployed thresholds from the config (policy:) are used instead.

--splits reads data/prepared/fsc_<split>.csv for each name, so "own" is the csv data/record_own.py writes.
Every split except valid also gets per clip results and tables per speaker and per phrase (by_speaker.csv,
by_phrase.csv), so our own voices can be compared with FSC test phrase by phrase.
"""
import argparse
import csv
import random
from collections import defaultdict

import numpy as np
import torch
import yaml

from src.actuators.registry import intent_to_command
from src.audio.features import clip_features, load_wav
from src.audio.labels import load_label_maps
from src.encoder.exits import from_config as exits_from_config
from src.encoder.exits import REJECT
from src.encoder.policy import evaluate_policy, run_policy
from src.encoder.student import from_config as enc_from_config
from src.encoder.train_exits import collect_outputs
from src.measure.common import new_run_dir, write_csv
from src.runtime.segmented import SegmentedEncoder

GRID = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99]
EARLY_REJECT = 0.9      # reject threshold at the early exits, fixed. the last exit just acts or rejects


def load_split(cfg: dict, split: str, limit: int | None = None, with_rows: bool = False) -> tuple:
    """All mels of a split in memory (N, n_mels, frames) plus labels (N, 4), and the csv rows if asked."""
    prep, a = cfg["prepared_dir"], cfg["audio"]
    maps = load_label_maps(f"{prep}/fsc_labels.json")
    rows = list(csv.DictReader(open(f"{prep}/fsc_{split}.csv", newline="")))
    if limit:
        random.Random(cfg["seed"]).shuffle(rows)
        rows = rows[:limit]
    mels = np.stack([clip_features(load_wav(r["path"], a["sample_rate"]), a["window_s"], a["n_mels"], a["n_fft"],
                                   a["hop"], a["sample_rate"]) for r in rows])
    ys = np.array([[maps["action"][r["action"]], maps["object"][r["object"]], maps["location"][r["location"]], -100]
                   for r in rows])
    return (mels, ys, rows) if with_rows else (mels, ys)


def torch_outputs(model, mels: np.ndarray, ys: np.ndarray, bs: int = 64) -> list:
    batches = [(torch.from_numpy(mels[i:i + bs]), torch.from_numpy(ys[i:i + bs])) for i in range(0, len(mels), bs)]
    outs, _ = collect_outputs(model, batches, "cpu")
    return outs


def tflite_outputs(paths: list, mels: np.ndarray) -> list:
    """Every exit for every clip, from the int8 (or fp32) tflite segments. Offline eval, so all three run."""
    enc = SegmentedEncoder(paths)
    outs = []
    for m in mels:
        enc.start(m)
        outs.append([enc.exit_fn(k) for k in range(len(paths))])
    return outs


def policies(t: float) -> dict:
    """The three policies we compare at act threshold t."""
    return {
        "early_reject": dict(act=[t, t, t], rej=[EARLY_REJECT, EARLY_REJECT, 1.0], allow=True),
        "early_noreject": dict(act=[t, t, t], rej=[2.0, 2.0, 2.0], allow=False),
        "full_reject": dict(act=[2.0, 2.0, t], rej=[2.0, 2.0, 2.0], allow=True),    # never stops early
    }


def cost(r: dict, lam: float, compute: float = 0.0) -> float:
    """Same idea as the training loss: wrong action costs lam, a reject costs 1.

    compute = price of one extra layer, in rejects. 0 means running more layers is free, so the pick
    always goes to the safest threshold and early exit hardly happens.
    """
    c = lam * r["false_action_rate"] + r["reject_rate"]
    if compute:
        c += compute * (r["mean_exit"] - 1)     # mean_exit 1 = everything stopped at the first exit, no extra layers
    return c


def sweep(outs: list, ys: np.ndarray, lam: float, split: str) -> list:
    rows = []
    for t in GRID:
        for name, p in policies(t).items():
            r = evaluate_policy(outs, ys, p["act"], p["rej"], allow_reject=p["allow"])
            r.update({"lambda": lam, "policy": name, "act_thresh": t, "split": split, "exit_counts": str(r["exit_counts"])})
            rows.append(r)
    return rows


def pick(val_rows: list, lam: float, compute: float = 0.0) -> dict:
    """Best act threshold per policy on valid by the asymmetric cost (plus the compute term)."""
    best = {}
    for r in val_rows:
        c = cost(r, lam, compute)
        if r["policy"] not in best or c < best[r["policy"]][0]:
            best[r["policy"]] = (c, r["act_thresh"])
    return {k: v[1] for k, v in best.items()}


def agreement(a: list, b: list) -> dict:
    """How much two sets of per exit outputs agree (a = torch fp32, b = tflite). Per exit."""
    res = {}
    for k in range(len(a[0])):
        same_intent = np.mean([(x[k]["action"].argmax(), x[k]["obj"].argmax(), x[k]["location"].argmax()) ==
                               (y[k]["action"].argmax(), y[k]["obj"].argmax(), y[k]["location"].argmax())
                               for x, y in zip(a, b)])
        same_dec = np.mean([x[k]["decision"].argmax() == y[k]["decision"].argmax() for x, y in zip(a, b)])
        diff = np.mean([np.abs(x[k]["action"] - y[k]["action"]).max() for x, y in zip(a, b)])
        res[f"exit{k + 1}_intent_agree"] = float(same_intent)
        res[f"exit{k + 1}_decision_agree"] = float(same_dec)
        res[f"exit{k + 1}_mean_max_logit_diff"] = float(diff)
    return res


def per_clip(outs: list, rows: list, pol: dict, labels: dict) -> list:
    """What the whole system does with each clip: decision, exit, predicted intent, and which command goes out.

    outcome: correct_action  a command was sent and it is the one the label asks for
             wrong_action    a command was sent and it is not the one asked for (the costly error)
             nothing_sent_ok the label has no device (washroom, heat, music) and nothing was sent
             missed          the label has a device but nothing was sent (rejected, or the intent had no device)
    """
    inv = {k: {i: v for v, i in m.items()} for k, m in labels.items()}
    res = []
    for o, r in zip(outs, rows):
        p = run_policy(lambda k: o[k], pol["act"], pol["rej"], allow_reject=pol["allow"])
        pred = (inv["action"][p.action], inv["object"][p.obj], inv["location"][p.location])
        acted = p.decision != REJECT
        want = intent_to_command(r["action"], r["object"], r["location"])
        sent = intent_to_command(*pred) if acted else None
        if sent is not None:
            outcome = "correct_action" if sent == want else "wrong_action"
        else:
            outcome = "nothing_sent_ok" if want is None else "missed"
        res.append({"path": r["path"], "speaker": r.get("speaker") or "fsc", "text": r["text"],
                    "expected": r.get("expected", ""), "decision": "reject" if not acted else "act",
                    "exit": p.exit_idx + 1, "p_act": p.p_act,
                    "label": " / ".join([r["action"], r["object"], r["location"]]), "pred": " / ".join(pred),
                    "intent_correct": int(pred == (r["action"], r["object"], r["location"])),
                    "sent": "" if sent is None else f"{sent.device} {sent.action}", "outcome": outcome})
    return res


def group(clips: list, key: str) -> list:
    """Rates per value of key ("speaker" or "text"). Every rate is over all clips in the group."""
    by = defaultdict(list)
    for c in clips:
        by[c[key]].append(c)
    out = []
    for k in sorted(by):
        g = by[k]
        n = len(g)
        acted = [c for c in g if c["decision"] == "act"]
        out.append({key: k, "n": n, "act_rate": len(acted) / n, "reject_rate": (n - len(acted)) / n,
                    "intent_acc": sum(c["intent_correct"] for c in g) / n,
                    "false_action_rate": sum(1 - c["intent_correct"] for c in acted) / n,
                    "correct_action_rate": sum(c["outcome"] == "correct_action" for c in g) / n,
                    "wrong_action_rate": sum(c["outcome"] == "wrong_action" for c in g) / n,
                    "nothing_sent_ok_rate": sum(c["outcome"] == "nothing_sent_ok" for c in g) / n,
                    "missed_rate": sum(c["outcome"] == "missed" for c in g) / n,
                    "mean_exit": sum(c["exit"] for c in g) / n,
                    "expected": ",".join(sorted({c["expected"] for c in g if c["expected"]}))})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_encoder.yaml")
    ap.add_argument("--lams", type=int, nargs="+", default=[1, 2, 5, 10])
    ap.add_argument("--int8", type=int, nargs="*", default=[], help="lambdas to also run through the int8 segments")
    ap.add_argument("--int8_only", action="store_true",
                    help="no torch checkpoints, only the int8 segments in export/lam<lambda>/ (what the Pi runs)")
    ap.add_argument("--splits", nargs="+", default=["valid", "test"],
                    help="fsc_<split>.csv names in prepared_dir, for example valid test own")
    ap.add_argument("--tag", default="distill")
    ap.add_argument("--limit", type=int, default=None, help="use a random subset of each split (quick check)")
    ap.add_argument("--seg_root", default="export", help="the int8 and fp32 segments are in <seg_root>/lam<lambda>/")
    ap.add_argument("--compute_cost", type=float, default=None,
                    help="price of one extra layer when picking thresholds, in rejects (default: policy.compute_cost)")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    compute = cfg["policy"].get("compute_cost", 0.0) if args.compute_cost is None else args.compute_cost
    print("compute cost per extra layer:", compute)
    torch.manual_seed(cfg["seed"])
    labels = load_label_maps(f"{cfg['prepared_dir']}/fsc_labels.json")
    data = {s: load_split(cfg, s, args.limit, with_rows=True) for s in args.splits}
    print({s: len(v[0]) for s, v in data.items()})
    report = [s for s in args.splits if s != "valid"]      # splits we report on (thresholds never tuned on them)
    out_dir = new_run_dir(f"exits_eval_{args.tag}")
    sweep_rows, chosen_rows, parity_rows, clip_rows, spk_rows, phrase_rows = [], [], [], [], [], []

    def report_split(split, outs, lam, pols, prec, chosen_on):
        for name, p in pols.items():
            r = evaluate_policy(outs, data[split][1], p["act"], p["rej"], allow_reject=p["allow"])
            r.update({"lambda": lam, "policy": name, "act_thresh": p["act"][-1], "split": split,
                      "exit_counts": str(r["exit_counts"]), "precision": prec, "chosen_on": chosen_on,
                      "compute_cost": compute if chosen_on == "valid" else ""})
            chosen_rows.append(r)
            print(lam, split, prec, name, {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()
                                           if k in ["false_action_rate", "reject_rate", "acc_when_acted", "mean_exit"]})
            tag = {"lambda": lam, "split": split, "precision": prec, "policy": name}
            clips = per_clip(outs, data[split][2], p, labels)
            clip_rows.extend({**tag, **c} for c in clips)
            spk_rows.extend({**tag, **g} for g in group(clips, "speaker"))
            phrase_rows.extend({**tag, **g} for g in group(clips, "text"))

    for lam in args.lams:
        outs = {}
        if not args.int8_only:
            model = exits_from_config(cfg, enc_from_config(cfg, "student"))
            model.load_state_dict(torch.load(f"checkpoints/exits_{args.tag}_lam{lam}.pt", map_location="cpu"))
            outs = {s: torch_outputs(model, *data[s][:2]) for s in data}
            prec0 = "fp32 torch"
        else:
            paths = [f"{args.seg_root}/lam{lam}/seg{i}_int8.tflite" for i in (1, 2, 3)]
            outs = {s: tflite_outputs(paths, data[s][0]) for s in data}
            prec0 = "int8 tflite"
        rows = {s: sweep(outs[s], data[s][1], lam, s) for s in data}
        for s in args.splits:
            sweep_rows += rows[s]
        if "valid" in data:
            chosen_on = "valid"
            pols = {name: policies(t)[name] for name, t in pick(rows["valid"], lam, compute).items()}
        else:
            chosen_on = "config"     # the deployed thresholds, same as the pipeline on the Pi
            pols = {"deployed": dict(act=cfg["policy"]["act_thresh"], rej=cfg["policy"]["reject_thresh"], allow=True)}
        for s in report:
            report_split(s, outs[s], lam, pols, prec0, chosen_on)
        if lam in args.int8 and not args.int8_only:
            for prec in ["int8", "fp32"]:
                paths = [f"{args.seg_root}/lam{lam}/seg{i}_{prec}.tflite" for i in (1, 2, 3)]
                for s in report:
                    tf_outs = tflite_outputs(paths, data[s][0])
                    if s == "test":
                        parity_rows.append({"lambda": lam, "precision": prec, "n_clips": len(tf_outs),
                                            **agreement(outs["test"], tf_outs)})
                        print(parity_rows[-1])
                    report_split(s, tf_outs, lam, pols, f"{prec} tflite", chosen_on)
    if sweep_rows:
        write_csv(out_dir / "sweep.csv", sweep_rows)
    if chosen_rows:
        write_csv(out_dir / ("chosen_test.csv" if report == ["test"] else "chosen.csv"), chosen_rows)
    if parity_rows:
        write_csv(out_dir / "int8_parity.csv", parity_rows)
    if clip_rows:
        write_csv(out_dir / "per_clip.csv", clip_rows)
        write_csv(out_dir / "by_speaker.csv", spk_rows)
        write_csv(out_dir / "by_phrase.csv", phrase_rows)
    print("wrote", out_dir)
    return out_dir


if __name__ == "__main__":
    main()
