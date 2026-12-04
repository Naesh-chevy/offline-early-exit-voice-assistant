"""Live mic capture: ring buffer of the last ~2 s plus a simple energy VAD."""
import threading

import numpy as np


class RingBuffer:
    """Keeps the newest `size` samples. Old audio is overwritten."""

    def __init__(self, size: int):
        self.buf = np.zeros(size, dtype=np.float32)
        self.size = size
        self.pos = 0       # next write index
        self.filled = 0    # how many valid samples we have, up to size
        self.lock = threading.Lock()

    def write(self, frames: np.ndarray) -> None:
        frames = np.asarray(frames, dtype=np.float32).ravel()
        if len(frames) >= self.size:  # chunk bigger than the buffer, only the tail matters
            frames = frames[-self.size:]
        n = len(frames)
        with self.lock:
            end = self.pos + n
            if end <= self.size:
                self.buf[self.pos:end] = frames
            else:
                k = self.size - self.pos
                self.buf[self.pos:] = frames[:k]
                self.buf[:n - k] = frames[k:]
            self.pos = end % self.size
            self.filled = min(self.size, self.filled + n)

    def clear(self) -> None:
        """Forget everything recorded so far (used after a command, so old audio can't trigger the wake word again)."""
        with self.lock:
            self.buf[:] = 0
            self.pos = 0
            self.filled = 0

    def read_last(self, n: int | None = None) -> np.ndarray:
        """Newest n samples in time order (oldest first). Fewer if we have not recorded n yet."""
        with self.lock:
            n = self.filled if n is None else min(n, self.filled)
            idx = (self.pos - n + np.arange(n)) % self.size
            return self.buf[idx].copy()


class EnergyVAD:
    """Speech if frame rms is over the threshold, stays on for a few frames after (hangover)."""

    def __init__(self, thresh: float = 0.01, hangover: int = 10):
        self.thresh = thresh
        self.hangover = hangover
        self.left = 0

    def update(self, frame: np.ndarray) -> bool:
        rms = float(np.sqrt(np.mean(np.square(frame)))) if len(frame) else 0.0
        if rms > self.thresh:
            self.left = self.hangover
            return True
        if self.left > 0:
            self.left -= 1
            return True
        return False


def vad_threshold_from_noise(noise: np.ndarray, frame: int, base: float, factor: float = 3.0,
                             ceiling: float = 0.04) -> float:
    """Speech threshold from a stretch of room noise: `factor` x the median frame rms (a cough or a click while
    calibrating doesn't move the median), never below `base` from the config and never above `ceiling`, so a noisy
    room can't push it so high that normal speech counts as silence.
    A fixed 0.01 sits right at the hiss of some USB mics (rms ~0.008), so every capture ran the full 4 s."""
    n = len(noise) // frame
    if n == 0:
        return base
    rms = np.sqrt(np.mean(np.square(noise[:n * frame].reshape(n, frame)), axis=1))
    return float(min(max(base, factor * float(np.median(rms))), max(base, ceiling)))


class MicStream:
    """sounddevice input stream that feeds the ring buffer. Use as a context manager."""

    def __init__(self, cfg: dict):
        self.sr = cfg["sample_rate"]
        self.frame = int(self.sr * cfg["frame_ms"] / 1000)
        self.device = cfg["device_index"]
        self.ring = RingBuffer(int(self.sr * cfg["ring_seconds"]))
        self.vad = EnergyVAD(cfg["vad_energy_thresh"], cfg["vad_hangover_frames"])
        self.speech = False
        self.sink = None      # set to a list to also collect every frame (used to record a command after the wake word)
        self.recording = None  # set to a list before starting to keep the whole session (live session log)
        self.stream = None

    def _callback(self, indata, frames, time_info, status):
        mono = indata[:, 0]
        self.ring.write(mono)
        self.speech = self.vad.update(mono)
        if self.sink is not None:
            self.sink.append(mono.copy())
        if self.recording is not None:
            self.recording.append(mono.copy())

    def __enter__(self):
        import sounddevice as sd
        try:
            self.stream = sd.InputStream(samplerate=self.sr, channels=1, dtype="float32",
                                         blocksize=self.frame, device=self.device, callback=self._callback)
        except sd.PortAudioError as e:
            raise SystemExit(f"no microphone found ({e}). Plug in the USB mic and check `arecord -l` lists it.") from e
        self.stream.start()
        return self

    def calibrate_vad(self, seconds: float = 1.5, factor: float = 3.0) -> dict:
        """Listen to the room for a moment (stay quiet) and set the speech threshold above its noise."""
        import time
        base = self.vad.thresh
        self.ring.clear()
        time.sleep(seconds)
        noise = self.ring.read_last()
        self.vad.thresh = vad_threshold_from_noise(noise, self.frame, base, factor)
        rms = float(np.sqrt(np.mean(noise ** 2))) if len(noise) else 0.0
        return {"noise_rms": rms, "vad_thresh": self.vad.thresh, "config_thresh": base}

    def __exit__(self, *exc):
        self.stream.stop()
        self.stream.close()


class FileMic(MicStream):
    """Plays a wav file into the same ring buffer / VAD / sink as the real mic, at real-time speed.
    For testing the live loop without speaking (python -m src.runtime.pipeline ... --replay file.wav)."""

    def __init__(self, cfg: dict, wav_path: str):
        super().__init__(cfg)
        self.path = wav_path
        self.done = threading.Event()

    def __enter__(self):
        import time

        import soundfile as sf
        x, sr = sf.read(self.path, dtype="float32", always_2d=True)
        assert sr == self.sr, f"{self.path} is {sr} Hz, the mic config wants {self.sr}"
        x = x[:, :1]

        def play():
            t0 = time.monotonic()
            for k, i in enumerate(range(0, len(x), self.frame)):
                if self.done.is_set():
                    return
                self._callback(x[i:i + self.frame], self.frame, None, None)
                wait = t0 + (k + 1) * self.frame / self.sr - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
            self.done.set()

        self.thread = threading.Thread(target=play, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.done.set()
