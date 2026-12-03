"""Wake word practice: say "marvin" and hear a beep on the earphone when the wake word model accepts it.

Only the wake word runs (no encoder, no commands, no LEDs). Prints every detection and every near miss
(p between --near and the threshold), and logs every check to results/<stamp>_marvin_practice/ like the live demo.
After a detection the buffer is cleared and the next check waits for 1 s of fresh audio, same as the live loop.

python -m src.runtime.marvin_practice                    # or scripts/marvin_practice.sh
python -m src.runtime.marvin_practice --replay take.wav  # rerun a recording, no mic
"""
import argparse
import time

import yaml

from src.audio.beep import Beeper
from src.audio.mic import FileMic, MicStream
from src.runtime.pipeline import wake_probability
from src.runtime.session_log import SessionLog
from src.runtime.tflite_runner import Segment


def practice(wake, mic, audio: dict, thresh: float, near: float, beeper=None, log=None, pause_s: float = 0.5):
    """Returns (detections, near_misses). Stops at Ctrl+C or when a replayed file ends."""
    sr, hits, misses = audio["sample_rate"], 0, 0
    while not (getattr(mic, "done", None) is not None and mic.done.is_set()):
        time.sleep(0.25)
        last = mic.ring.read_last(sr)
        if len(last) < sr:
            if log:
                log.poll(len(last) / sr, None)
            continue
        p = wake_probability(wake, last, audio)
        if log:
            log.poll(1.0, p)
        t = f"[{log.now():7.2f} s] " if log else ""
        if p >= thresh:
            hits += 1
            if beeper:
                beeper.beep()
            print(f"{t}MARVIN #{hits}  p={p:.2f}  BEEP", flush=True)
            if log:
                log.event("wake", f"p={p:.3f}", p_wake=round(p, 3))
            time.sleep(pause_s)
            mic.ring.clear()
            if log:
                log.event("buffer_cleared", f"pause {pause_s:.1f} s, waiting for 1 s of fresh audio")
        elif p >= near:
            misses += 1
            print(f"{t}   near miss  p={p:.2f}  (needs {thresh:.2f})", flush=True)
    return hits, misses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wake", default="export/wakeword_int8.tflite")
    ap.add_argument("--device_cfg", default="configs/device.yaml")
    ap.add_argument("--enc_cfg", default="configs/train_encoder.yaml")
    ap.add_argument("--wake_thresh", type=float, default=0.5)
    ap.add_argument("--near", type=float, default=0.2, help="print scores from here up to the threshold")
    ap.add_argument("--pause", type=float, default=0.5, help="seconds after a detection before listening again")
    ap.add_argument("--no_beep", action="store_true")
    ap.add_argument("--replay", default=None, help="play this 16 kHz wav as the mic")
    args = ap.parse_args()
    dev = yaml.safe_load(open(args.device_cfg))
    audio = yaml.safe_load(open(args.enc_cfg))["audio"]
    wake = Segment(args.wake, n_threads=dev["n_threads"])
    mic = FileMic(dev["mic"], args.replay) if args.replay else MicStream(dev["mic"])
    mic.recording = []
    beeper = None if (args.no_beep or args.replay) else Beeper(sample_rate=dev["mic"]["sample_rate"])
    with mic:
        log = SessionLog(wake_thresh=args.wake_thresh, sample_rate=dev["mic"]["sample_rate"], kind="marvin_practice")
        print(f"session log: {log.dir}/", flush=True)
        print(f"say 'marvin' (beep = accepted, threshold {args.wake_thresh}); Ctrl+C to stop", flush=True)
        try:
            hits, misses = practice(wake, mic, audio, args.wake_thresh, args.near, beeper, log, args.pause)
            print(f"\n{hits} detections, {misses} near misses", flush=True)
        except KeyboardInterrupt:
            pass
        finally:
            log.close(mic.recording)
            print(f"\nstopped. see timeline.txt for every score: {log.dir}/", flush=True)


if __name__ == "__main__":
    main()
