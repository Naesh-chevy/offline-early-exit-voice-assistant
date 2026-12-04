"""Log of one live session, so the wake word, the 1 s refill of the buffer and the cooldown can be checked afterwards.

results/<stamp>_live_session/   (marvin_practice.py writes <stamp>_marvin_practice/, same files)
  timeline.txt   every wake check (time, seconds of audio in the buffer, p(marvin)), wake detections marked
                 with <<<, the command, the LED state the listener reported, cooldown and buffer clears
  wake_log.csv   the same wake checks as a table (t_s, buffered_s, p_wake, above_thresh) for plots and tuning
  events.csv     one row per event (wake, command, led, cooldown, buffer_cleared)
  session.wav    the whole session from the mic, same time axis as the logs (git ignores *.wav)
"""
import csv
import datetime
import json
import time
from pathlib import Path

import numpy as np


class SessionLog:
    def __init__(self, root: str = "results", wake_thresh: float = 0.5, sample_rate: int = 16000,
                 kind: str = "live_session"):
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.dir = Path(root) / f"{stamp}_{kind}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.thresh, self.sr = wake_thresh, sample_rate
        self.t0 = time.monotonic()
        self.timeline = open(self.dir / "timeline.txt", "w", encoding="utf-8")
        self.wake_f = open(self.dir / "wake_log.csv", "w", newline="", encoding="utf-8")
        self.wake_w = csv.writer(self.wake_f)
        self.wake_w.writerow(["t_s", "buffered_s", "p_wake", "above_thresh"])
        self.ev_f = open(self.dir / "events.csv", "w", newline="", encoding="utf-8")
        self.ev_w = csv.writer(self.ev_f)
        self.ev_w.writerow(["t_s", "event", "details"])
        self.line(f"session {stamp}, wake threshold {wake_thresh}")

    def now(self) -> float:
        return time.monotonic() - self.t0

    def line(self, text: str) -> None:
        self.timeline.write(f"{self.now():8.2f} s  {text}\n")
        self.timeline.flush()

    def poll(self, buffered_s: float, p_wake: float | None) -> None:
        """One wake check. p_wake None = buffer still refilling, so the check was skipped."""
        t = self.now()
        if p_wake is None:
            self.wake_w.writerow([f"{t:.2f}", f"{buffered_s:.2f}", "", ""])
            self.line(f"buffer {buffered_s:.2f} s  (refilling, wake check skipped)")
        else:
            above = p_wake >= self.thresh
            self.wake_w.writerow([f"{t:.2f}", f"{buffered_s:.2f}", f"{p_wake:.3f}", int(above)])
            mark = f"  <<< ABOVE {self.thresh:.2f} -> WAKE" if above else ""
            self.line(f"buffer {buffered_s:.2f} s  p(marvin)={p_wake:.3f}{mark}")
        self.wake_f.flush()

    def event(self, kind: str, text: str = "", **details) -> None:
        self.ev_w.writerow([f"{self.now():.2f}", kind, json.dumps(details, default=str)])
        self.ev_f.flush()
        self.line(f"{kind.upper()} {text}".rstrip())

    def close(self, audio_chunks: list | None = None) -> None:
        if audio_chunks:
            import soundfile as sf
            sf.write(self.dir / "session.wav", np.concatenate(audio_chunks), self.sr, subtype="PCM_16")
        self.line("session end")
        for f in (self.timeline, self.wake_f, self.ev_f):
            f.close()
