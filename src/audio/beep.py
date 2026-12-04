"""Short beep on the earphone / speaker when the wake word is heard.

Plays from a background thread on its own output stream, so the mic input stream keeps running (checked on the
pi with the AB13X usb earphone: no capture gaps or overflow flags, leak into the mic about 0.004 rms, under the
0.01 speech threshold). If there is no output device the beeper prints one warning and stays silent.
"""
import threading

import numpy as np


def tone(freqs=(880, 1320), ms: int = 70, volume: float = 0.3, sr: int = 16000) -> np.ndarray:
    """Rising two note beep with 10 ms fades (no clicks)."""
    n = int(sr * ms / 1000)
    t = np.arange(n) / sr
    env = np.minimum(1.0, np.minimum(t, t[::-1]) / 0.01)
    return np.concatenate([volume * np.sin(2 * np.pi * f * t) * env for f in freqs]).astype(np.float32)


class Beeper:
    def __init__(self, device=None, sample_rate: int = 16000, volume: float = 0.3):
        self.device, self.sr = device, sample_rate
        self.sound = tone(volume=volume, sr=sample_rate)
        self.broken = False

    def _play(self):
        try:
            import sounddevice as sd
            with sd.OutputStream(samplerate=self.sr, channels=1, dtype="float32", device=self.device) as out:
                out.write(self.sound.reshape(-1, 1))
        except Exception as e:   # no speaker, device busy: never stop the assistant for a beep
            if not self.broken:
                print(f"(beep disabled: {e})", flush=True)
            self.broken = True

    def beep(self) -> None:
        if not self.broken:
            threading.Thread(target=self._play, daemon=True).start()
