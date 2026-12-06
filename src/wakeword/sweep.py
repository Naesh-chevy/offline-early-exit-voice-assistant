"""Wake word threshold sweep: false rejects against false accepts per hour, for thresholds 0.1 to 0.95.

usage:
  python -m src.wakeword.sweep                                   # SC test clips + held out SC noise
  python -m src.wakeword.sweep --noise_wav data/own/noise/room.wav --own_wake data/own/wake
  python -m src.wakeword.sweep --max_fa_per_hour 0.5             # stricter rule for the operating point

Every number comes from the int8 model (the one the Pi runs). Probabilities are computed once per clip or window,
then every threshold is just a comparison, so the sweep is cheap. Writes sweep.csv and sweep.png in a results folder.

Two false accept counts:
  windows per hour: every 1 s window (0.25 s hop) over the threshold counts. Same as train.py, an upper bound,
                    because one noise burst is seen by about four overlapping windows.
  events per hour:  a run of back to back windows over the threshold counts once. This is closer to what the
                    live pipeline does, because after a wake it stops checking while it listens to the command.

Operating point: the lowest false reject rate (SC test wake clips) among thresholds whose false accept EVENTS per
hour stay at or under --max_fa_per_hour. The real room noise is used for that when it is given, because it is the
honest number; otherwise the held out SC noise (only about 80 s, so it is coarse).
"""
import argparse
import csv
import glob
import os

import numpy as np
import yaml

from src.audio.features import clip_features, load_wav
from src.measure.common import new_run_dir, write_csv
from src.runtime.tflite_runner import Segment
from src.wakeword.train import load_noise, metrics, noise_windows, wake_probs_tflite

NOT = "not measured"


def thresholds(lo: float = 0.10, hi: float = 0.95, step: float = 0.05) -> list:
    return [round(float(t), 4) for t in np.arange(lo, hi + step / 2, step)]


def fa_counts(window_probs: np.ndarray, file_id: np.ndarray, thr: float) -> tuple:
    """(windows over thr, events over thr). An event is a run of consecutive windows over thr in one file."""
    hit = window_probs > thr
    windows = int(hit.sum())
    starts = hit.copy()
    starts[1:] &= ~(hit[:-1] & (file_id[1:] == file_id[:-1]))   # a hit right after a hit in the same file is the same event
    return windows, int(starts.sum())


def clip_mels(waves: list, cfg: dict) -> tuple:
    """1 s windows (0.25 s hop) of each clip, plus which clip each window came from. Short clips are padded."""
    a = cfg["audio"]
    n, hop = int(a["sample_rate"] * a["window_s"]), int(a["sample_rate"] * 0.25)
    mels, owner = [], []
    for i, w in enumerate(waves):
        starts = range(0, max(1, len(w) - n + 1), hop)
        for s in starts:
            mels.append(clip_features(w[s:s + n], a["window_s"], a["n_mels"], a["n_fft"], a["hop"], a["sample_rate"]))
            owner.append(i)
    return np.stack(mels), np.array(owner)


def max_per_clip(window_probs: np.ndarray, owner: np.ndarray, n_clips: int) -> np.ndarray:
    """A clip counts as 'woke' if any of its windows fires, the same thing the live loop would do."""
    out = np.zeros(n_clips, dtype=np.float32)
    np.maximum.at(out, owner, window_probs)
    return out


def sweep_rows(thrs: list, sc: dict | None, noises: dict, own_wake: np.ndarray | None,
               own_neg: np.ndarray | None) -> list:
    """One row per threshold. sc = {probs, labels}; noises = name -> {probs, file_id, secs}; own_* = per clip probs."""
    rows = []
    for t in thrs:
        r = {"threshold": t}
        if sc is not None:
            m = metrics(sc["probs"], sc["labels"], t)
            r.update({"sc_accuracy": m["accuracy"], "sc_false_reject_rate": m["false_reject_rate"],
                      "sc_false_accept_clips": m["false_accept_clips"]})
        else:
            r.update({"sc_accuracy": NOT, "sc_false_reject_rate": NOT, "sc_false_accept_clips": NOT})
        for name in ["sc_noise", "room_noise"]:
            nz = noises.get(name)
            if nz is None:
                r[f"{name}_fa_windows_per_hour"] = NOT
                r[f"{name}_fa_events_per_hour"] = NOT
                continue
            win, ev = fa_counts(nz["probs"], nz["file_id"], t)
            hours = nz["secs"] / 3600
            r[f"{name}_fa_windows_per_hour"] = win / hours
            r[f"{name}_fa_events_per_hour"] = ev / hours
        r["own_false_reject_rate"] = NOT if own_wake is None else float((own_wake <= t).mean())
        r["own_neg_false_accept_rate"] = NOT if own_neg is None else float((own_neg > t).mean())
        rows.append(r)
    return rows


def pick_operating_point(rows: list, max_fa: float) -> tuple:
    """Index of the chosen row and a one line reason. See the module docstring for the rule."""
    src = "room_noise" if rows[0]["room_noise_fa_events_per_hour"] != NOT else "sc_noise"
    fa_key = f"{src}_fa_events_per_hour"
    if rows[0][fa_key] == NOT:
        return None, "no noise was given, so false accepts per hour cannot be measured and no point is picked"
    frr_key = "sc_false_reject_rate" if rows[0]["sc_false_reject_rate"] != NOT else "own_false_reject_rate"
    ok = [i for i, r in enumerate(rows) if r[fa_key] <= max_fa]
    if not ok:
        i = min(range(len(rows)), key=lambda j: (rows[j][fa_key], -rows[j]["threshold"]))
        return i, (f"no threshold reaches {max_fa} false accepts per hour on {src}; "
                   f"picked the one with the fewest ({rows[i][fa_key]:.1f}/h)")
    if rows[0][frr_key] == NOT:
        i = ok[0]
        return i, f"lowest threshold with at most {max_fa} false accepts per hour on {src} (no wake clips to score)"
    i = min(ok, key=lambda j: (rows[j][frr_key], rows[j][fa_key], rows[j]["threshold"]))
    return i, (f"lowest {frr_key} ({rows[i][frr_key]:.3f}) among thresholds with at most {max_fa} "
               f"false accepts per hour on {src} ({rows[i][fa_key]:.2f}/h)")


def plot(rows: list, chosen: int | None, path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed, skipping the plot (pip install matplotlib)")
        return False
    frr_key = "sc_false_reject_rate" if rows[0]["sc_false_reject_rate"] != NOT else "own_false_reject_rate"
    if rows[0][frr_key] == NOT:
        print("no wake clips, nothing to plot")
        return False
    src = "room_noise" if rows[0]["room_noise_fa_events_per_hour"] != NOT else "sc_noise"
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for name, label, mk in [("sc_noise", "held out SC noise", "o"), ("room_noise", "room noise (Pi mic)", "s")]:
        key = f"{name}_fa_events_per_hour"
        if rows[0][key] == NOT:
            continue
        x = [r[key] for r in rows]
        y = [100 * r[frr_key] for r in rows]
        ax.plot(x, y, marker=mk, label=label)
        for r, xi, yi in zip(rows, x, y):
            if round(r["threshold"] * 100) % 20 == 10:       # label every other point so it stays readable
                ax.annotate(f'{r["threshold"]:.2f}', (xi, yi), textcoords="offset points", xytext=(4, 4), fontsize=7)
        if chosen is not None and name == src:
            ax.plot([x[chosen]], [y[chosen]], marker="*", markersize=14, color="black", linestyle="none")
    if chosen is not None:
        ax.plot([], [], marker="*", color="black", linestyle="none", label=f'chosen {rows[chosen]["threshold"]:.2f}')
    ax.set_xscale("symlog", linthresh=1.0)
    ax.set_xlabel("false accepts per hour (events)")
    ax.set_ylabel(f"false reject rate (%), {'SC test' if frr_key.startswith('sc') else 'own clips'}")
    ax.set_title("Wake word threshold sweep, int8")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def wav_files(path: str | None) -> list:
    if not path:
        return []
    if os.path.isdir(path):
        return sorted(glob.glob(os.path.join(path, "**", "*.wav"), recursive=True))
    return sorted(glob.glob(path))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_wakeword.yaml")
    ap.add_argument("--model", default=None, help="int8 tflite, default is out.tflite in the config")
    ap.add_argument("--sc_test", default="data/prepared/sc_test.csv", help="speech commands test manifest")
    ap.add_argument("--no_sc", action="store_true", help="skip the speech commands test clips and noise")
    ap.add_argument("--noise_wav", nargs="*", default=[], help="real room noise, all of it is held out")
    ap.add_argument("--own_wake", default=None, help="folder (or glob) of our own 'marvin' clips")
    ap.add_argument("--own_neg", default=None, help="folder (or glob) of our own non wake clips (sound alikes)")
    ap.add_argument("--max_fa_per_hour", type=float, default=1.0)
    ap.add_argument("--lo", type=float, default=0.10)
    ap.add_argument("--hi", type=float, default=0.95)
    ap.add_argument("--step", type=float, default=0.05)
    ap.add_argument("--run_name", default="wakeword_sweep")
    ap.add_argument("--target", default="laptop", help="written into the csv (laptop or pi4)")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(open(args.config))
    sr = cfg["audio"]["sample_rate"]
    seg = Segment(args.model or cfg["out"]["tflite"])
    probs = lambda mels: wake_probs_tflite(seg, mels)

    sc, noises, counts = None, {}, {}
    if not args.no_sc and os.path.exists(args.sc_test):
        rows = list(csv.DictReader(open(args.sc_test, newline="")))
        mels, owner = clip_mels([load_wav(r["path"], sr) for r in rows], cfg)
        sc = {"probs": max_per_clip(probs(mels), owner, len(rows)), "labels": [r["is_wake"] == "1" for r in rows]}
        counts["n_sc_clips"] = len(rows)
        counts["n_sc_wake"] = int(sum(sc["labels"]))
        print(f"sc test: {len(rows)} clips, {counts['n_sc_wake']} wake")
    elif not args.no_sc:
        print(f"{args.sc_test} not found, skipping the SC test clips (run data/prepare.py sc)")
    if not args.no_sc and os.path.isdir(cfg["noise_dir"]):
        _, held = load_noise(cfg["noise_dir"], sr)          # the same 20% train.py never trained on
        mels, fid, secs = noise_windows(held, cfg)
        noises["sc_noise"] = {"probs": probs(mels), "file_id": fid, "secs": secs}
        counts["sc_noise_seconds"] = secs
        print(f"held out SC noise: {secs:.0f} s, {len(mels)} windows")
    if args.noise_wav:
        waves = [load_wav(p, sr) for p in args.noise_wav]
        mels, fid, secs = noise_windows(waves, cfg)
        noises["room_noise"] = {"probs": probs(mels), "file_id": fid, "secs": secs}
        counts["room_noise_seconds"] = secs
        print(f"room noise: {secs / 60:.1f} min, {len(mels)} windows")
    own = {}
    for key, path in [("own_wake", args.own_wake), ("own_neg", args.own_neg)]:
        files = wav_files(path)
        if path and not files:
            print(f"no wav files in {path}")
        if files:
            mels, owner = clip_mels([load_wav(p, sr) for p in files], cfg)
            own[key] = max_per_clip(probs(mels), owner, len(files))
            counts[f"n_{key}_clips"] = len(files)
            print(f"{key}: {len(files)} clips")
    if sc is None and not noises and not own:
        raise SystemExit("nothing to score: give SC data, --noise_wav or --own_wake")

    rows = sweep_rows(thresholds(args.lo, args.hi, args.step), sc, noises, own.get("own_wake"), own.get("own_neg"))
    chosen, why = pick_operating_point(rows, args.max_fa_per_hour)
    for i, r in enumerate(rows):
        r["chosen"] = int(i == chosen)
        r["model"] = args.model or cfg["out"]["tflite"]
        r.update({k: counts.get(k, 0) for k in ["n_sc_clips", "n_sc_wake", "sc_noise_seconds",
                                                "room_noise_seconds", "n_own_wake_clips", "n_own_neg_clips"]})
    out = new_run_dir(args.run_name)
    write_csv(out / "sweep.csv", rows, args.target)
    plot(rows, chosen, out / "sweep.png")
    (out / "chosen.txt").write_text(
        ("chosen threshold: none\n" if chosen is None else f"chosen threshold: {rows[chosen]['threshold']}\n")
        + f"rule: {why}\n")
    print("chosen:", None if chosen is None else rows[chosen]["threshold"], "-", why)
    print("wrote", out)
    return out


if __name__ == "__main__":
    main()
