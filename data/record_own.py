"""Record our own voices: "marvin" clips for the wake word and the command phrases for the assistant.

usage:
  python data/record_own.py --speaker zoya                 # wake clips, then commands
  python data/record_own.py --speaker zoya --what wake     # only the 30 "marvin" clips
  python data/record_own.py --speaker zoya --what cmd      # only the commands, 10 of each phrase
  python data/record_own.py --list_devices                 # find the mic index, then pass --device N

For every clip it shows the phrase, waits for Enter, records at 16 kHz mono and saves it:
  commands: data/own/<speaker>/<number>.wav, plus one row in data/prepared/fsc_own.csv
  wake:     data/own/wake/<speaker>_<number>.wav (1 s, centered on the loudest part)

fsc_own.csv starts with the same columns as fsc_test.csv (path, action, object, location, text), so
eval_exits.py reads it like any other split. Extra columns after those: speaker, expected, condition.
Labels come from the phrase table below, never from what the model hears. Do not edit them afterwards.

At the prompt: Enter = record, r = redo the last clip, s = skip this one, q = quit. Running it again picks up
where it stopped (it counts the clips already in the csv for this speaker and phrase).
"""
import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np

SR = 16000
CMD_SECONDS = 4.0
WAKE_RECORD_SECONDS = 2.0    # a bit of slack to say the word, then we keep the loudest 1 s
WAKE_KEEP_SECONDS = 1.0
FSC_COLS = ["path", "action", "object", "location", "text"]
EXTRA_COLS = ["speaker", "expected", "condition"]

# phrase, action, object, location (FSC label names), what the system should do
# no room said = living room. washroom is an FSC room with no device. "living room" is never said in FSC,
# its label is location none because that is the label our registry maps to the living room.
PHRASES = [
    ("turn on the lights", "activate", "lights", "none", "act"),
    ("turn off the lights", "deactivate", "lights", "none", "act"),
    ("turn on the kitchen lights", "activate", "lights", "kitchen", "act"),
    ("turn off the kitchen lights", "deactivate", "lights", "kitchen", "act"),
    ("turn on the bedroom lights", "activate", "lights", "bedroom", "act"),
    ("turn off the bedroom lights", "deactivate", "lights", "bedroom", "act"),
    ("switch on the lights", "activate", "lights", "none", "act"),
    ("lights on", "activate", "lights", "none", "act"),
    ("turn the lights off", "deactivate", "lights", "none", "act"),
    ("turn on the washroom lights", "activate", "lights", "washroom", "ignore_no_device"),
    ("turn up the heat", "increase", "heat", "none", "ignore_no_device"),
    ("play music", "activate", "music", "none", "ignore_no_device"),
    ("turn on the living room lights", "activate", "lights", "none", "act_not_in_fsc"),
]
# what to vary while recording, cycled so every phrase gets a mix
CONDITIONS = ["close, quiet", "about 1 m away", "about 3 m away", "with background noise (fan, music, talking)"]


def loudest_window(wave: np.ndarray, n: int, sr: int = SR) -> np.ndarray:
    """The n samples with the most energy (10 ms steps), so a 1 s wake clip is centered on the word."""
    if len(wave) <= n:
        return np.pad(wave, (0, n - len(wave))).astype(np.float32)
    step = sr // 100
    energy = np.convolve(wave.astype(np.float64) ** 2, np.ones(n), mode="valid")[::step]
    s = int(np.argmax(energy)) * step
    return wave[s:s + n].astype(np.float32)


def read_rows(manifest: Path) -> list:
    if not manifest.exists():
        return []
    with open(manifest, newline="") as f:
        return list(csv.DictReader(f))


def append_row(manifest: Path, row: dict) -> None:
    """Append one row, write the header first if the file is new. Column order is fixed."""
    manifest.parent.mkdir(parents=True, exist_ok=True)
    new = not manifest.exists() or manifest.stat().st_size == 0
    with open(manifest, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FSC_COLS + EXTRA_COLS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in FSC_COLS + EXTRA_COLS})


def drop_last_row(manifest: Path) -> dict | None:
    rows = read_rows(manifest)
    if not rows:
        return None
    last = rows.pop()
    with open(manifest, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FSC_COLS + EXTRA_COLS)
        w.writeheader()
        w.writerows([{k: r.get(k, "") for k in FSC_COLS + EXTRA_COLS} for r in rows])
    return last


def next_number(folder: Path, prefix: str = "") -> int:
    """First free clip number in folder (files are <prefix><number>.wav, 3 digits)."""
    nums = [int(p.stem[len(prefix):]) for p in folder.glob(f"{prefix}*.wav") if p.stem[len(prefix):].isdigit()]
    return max(nums) + 1 if nums else 0


def done_counts(rows: list, speaker: str) -> dict:
    out: dict = {}
    for r in rows:
        if r.get("speaker") == speaker:
            out[r["text"]] = out.get(r["text"], 0) + 1
    return out


def save_wav(path: Path, wave: np.ndarray, sr: int = SR) -> None:
    import soundfile as sf
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(wave, -1, 1).astype(np.float32), sr, subtype="PCM_16")


def record(seconds: float, device=None, sr: int = SR) -> np.ndarray:
    import sounddevice as sd
    wave = sd.rec(int(seconds * sr), samplerate=sr, channels=1, dtype="float32", device=device)
    sd.wait()
    return wave[:, 0]


def level_warning(wave: np.ndarray) -> str:
    peak = float(np.abs(wave).max()) if len(wave) else 0.0
    if peak >= 0.99:
        return "  (clipped, move back a little or lower the mic gain)"
    if peak < 0.02:
        return "  (very quiet, is the right mic selected?)"
    return ""


def ask(prompt: str, inp=input) -> str:
    try:
        return inp(prompt).strip().lower()
    except EOFError:
        return "q"


def plan(what: str, n_wake: int, n_cmd: int, speaker: str, rows: list, root: Path) -> list:
    """Everything still to record, as (kind, text, labels or None, condition). Resumes from what exists."""
    todo = []
    if what in ("wake", "all"):
        have = len(list((root / "wake").glob(f"{speaker}_*.wav")))
        for i in range(have, n_wake):
            todo.append(("wake", "marvin", None, CONDITIONS[i % len(CONDITIONS)]))
    if what in ("cmd", "all"):
        done = done_counts(rows, speaker)
        for i in range(n_cmd):            # round robin over the phrases so a quit half way still covers all of them
            for p in PHRASES:
                if done.get(p[0], 0) <= i:
                    todo.append(("cmd", p[0], p, CONDITIONS[i % len(CONDITIONS)]))
    return todo


def run(args, rec=record, inp=input, out=print) -> int:
    root, manifest = Path(args.own_dir), Path(args.manifest)
    todo = plan(args.what, args.n_wake, args.n_cmd, args.speaker, read_rows(manifest), root)
    out(f"{len(todo)} clips to record for {args.speaker}. Enter = record, r = redo last, s = skip, q = quit")
    last = None      # (kind, path) of the last saved clip, for redo
    i, saved = 0, 0
    while i < len(todo):
        kind, text, labels, cond = todo[i]
        secs = WAKE_RECORD_SECONDS if kind == "wake" else CMD_SECONDS
        key = ask(f"[{i + 1}/{len(todo)}] {cond}. Say: \"{text}\"  ", inp)
        if key == "q":
            break
        if key == "s":
            i += 1
            continue
        if key == "r":
            if last is None:
                out("nothing to redo yet")
                continue
            kind_l, path_l, item_l = last
            os.remove(path_l)
            if kind_l == "cmd":
                drop_last_row(manifest)
            out(f"removed {path_l}, recording it again")
            todo.insert(i, item_l)             # the same item comes up next, even if something was skipped since
            saved -= 1
            last = None
            continue
        out("  recording..." if kind == "cmd" else "  recording, say it once...")
        time.sleep(0.15)                       # the Enter key click should not land in the clip
        wave = rec(secs, args.device)
        if kind == "wake":
            wave = loudest_window(wave, int(WAKE_KEEP_SECONDS * SR))
            path = root / "wake" / f"{args.speaker}_{next_number(root / 'wake', args.speaker + '_'):03d}.wav"
            save_wav(path, wave)
        else:
            path = root / args.speaker / f"{next_number(root / args.speaker):03d}.wav"
            save_wav(path, wave)
            _, action, obj, loc, expected = labels
            append_row(manifest, {"path": path.as_posix(), "action": action, "object": obj, "location": loc,
                                  "text": text, "speaker": args.speaker, "expected": expected, "condition": cond})
        out(f"  saved {path}{level_warning(wave)}")
        last = (kind, path, todo[i])
        saved += 1
        i += 1
    out(f"done, {saved} clips saved this session")
    return saved


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--speaker", help="short lowercase name, used in file names (for example zoya)")
    ap.add_argument("--what", choices=["all", "wake", "cmd"], default="all")
    ap.add_argument("--n_wake", type=int, default=30)
    ap.add_argument("--n_cmd", type=int, default=10, help="clips per command phrase")
    ap.add_argument("--device", type=int, default=None, help="input device index (see --list_devices)")
    ap.add_argument("--own_dir", default="data/own")
    ap.add_argument("--manifest", default="data/prepared/fsc_own.csv")
    ap.add_argument("--list_devices", action="store_true")
    args = ap.parse_args(argv)
    if args.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
        return 0
    if not args.speaker or not args.speaker.replace("_", "").isalnum():
        ap.error("--speaker is needed, letters, digits and _ only")
    args.speaker = args.speaker.lower()
    return run(args)


if __name__ == "__main__":
    main()
