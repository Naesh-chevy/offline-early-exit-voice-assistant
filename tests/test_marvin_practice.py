import threading

import numpy as np

from src.audio.beep import Beeper, tone


def test_tone_is_short_quiet_and_clickless():
    x = tone()
    assert 0.1 < len(x) / 16000 < 0.2 and np.abs(x).max() <= 0.3
    assert abs(x[0]) < 0.01 and abs(x[-1]) < 0.01


def test_beeper_never_raises_without_a_speaker(monkeypatch):
    import sounddevice as sd

    def boom(*a, **k):
        raise sd.PortAudioError("no output device")
    monkeypatch.setattr(sd, "OutputStream", boom)
    b = Beeper()
    b._play()
    assert b.broken
    b.beep()   # silent no-op now


def test_practice_beeps_once_per_marvin_and_counts_near_misses(monkeypatch, tmp_path):
    import src.runtime.marvin_practice as M
    from src.runtime.session_log import SessionLog
    monkeypatch.setattr(M.time, "sleep", lambda s: None)
    scores = iter([0.05, 0.3, 0.95, 0.1, 0.9])
    done = threading.Event()

    def fake_p(wake, wave, audio):
        try:
            return next(scores)
        except StopIteration:
            done.set()
            return 0.0
    monkeypatch.setattr(M, "wake_probability", fake_p)

    class Mic:
        def __init__(self):
            self.done, self.cleared = done, 0
            mic = self

            class Ring:
                def read_last(self, n):
                    return np.zeros(n, dtype=np.float32)

                def clear(self):
                    mic.cleared += 1
            self.ring = Ring()

    beeps = []
    beeper = type("B", (), {"beep": lambda self: beeps.append(1)})()
    log = SessionLog(root=str(tmp_path), kind="marvin_practice")
    mic = Mic()
    flashes = []
    led = type("L", (), {"pin": 18, "flash": lambda self: flashes.append(1)})()
    hits, misses = M.practice(None, mic, {"sample_rate": 16000}, 0.5, 0.2, beeper, log, led=led)
    log.close()
    assert (hits, misses, len(beeps), len(flashes), mic.cleared) == (2, 1, 2, 2, 2)
    assert log.dir.name.endswith("_marvin_practice")
    assert (log.dir / "timeline.txt").read_text().count("<<< ABOVE") == 2


def test_wake_led_turns_off_by_itself():
    import time

    from src.runtime.marvin_practice import WakeLed

    class Led:
        def __init__(self, pin):
            self.is_on = False

        def on(self):
            self.is_on = True

        def off(self):
            self.is_on = False
    w = WakeLed(18, seconds=0.05, led_factory=Led)
    w.flash()
    assert w.led.is_on
    time.sleep(0.2)
    assert not w.led.is_on


def test_practice_led_is_the_green_wake_led():
    from src.runtime.marvin_practice import wake_led_pin
    assert wake_led_pin({"led_pin": 18, "status_led_pins": {"wake": 22, "reject": 23}}) == 22
    assert wake_led_pin({"led_pin": 18}) == 18
    assert wake_led_pin({"led_pin": 18, "status_led_pins": {"wake": None}}) == 18
