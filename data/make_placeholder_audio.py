"""Make PLACEHOLDER audio with an offline TTS (Piper), so the wake word and own voice code can be built and tested
before the real recordings exist. Every file is synthetic. Never report a number from these clips as a result.

What it makes (all 16 kHz mono 16 bit, every file name starts with the prefix, default 147_0_):
  wake/      "marvin" clips, 1 s, random TTS speaker, distance, room echo and background noise  (C2.3)
  wake_neg/  words that sound like marvin (hard negatives for false accepts)                    (C2.4)
  cmd/       the command phrases from TEAM_TASKS C3.2, 4 s, with FSC style labels               (C3)
  session/   "marvin ... <command>" in one 6 s file, for testing the live pipeline end to end   (C4.2, A7)
  noise/     synthetic room noise (fan, mains hum, distant talk, clicks), stands in for the Pi mic recording (C2.2)
  manifest.csv   path, action, object, location, text (same as fsc_test.csv) + kind, expected, augmentation columns

usage:
  pip install piper-tts
  python -m piper.download_voices --download-dir data/raw/tts_voices en_US-libritts_r-medium
  python data/make_placeholder_audio.py                       # 10 min of room noise
  python data/make_placeholder_audio.py --noise_minutes 120   # same length as the real recording plan (~230 MB)

Output goes to data/own/placeholder_<prefix>/ (git ignored). Same seed = same files on every machine.
Replace the folder content with real recordings later and keep the same names and manifest columns.
"""
import argparse
import csv
import io
import wave
from pathlib import Path

import numpy as np

SR = 16000

# phrase, action, object, location, what the system should do. Labels use the FSC names (fsc_labels.json).
# no room = living room (README scope). washroom is an FSC room but not a device we have.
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
NEG_WORDS = ["marvel", "martin", "marlin", "carving", "marble", "garden", "morning", "starving"]
DISTRACT = ["what time is it", "dinner is ready", "did you see the game", "I will be back soon",
            "the weather is nice today", "can you pass the salt", "turn the page", "call me later"]


def load_voice(path):
    from piper import PiperVoice
    return PiperVoice.load(path)


def tts(voice, text, speaker, length_scale):
    from piper import SynthesisConfig
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        voice.synthesize_wav(text, w, syn_config=SynthesisConfig(speaker_id=speaker, length_scale=length_scale))
    buf.seek(0)
    with wave.open(buf, "rb") as r:
        sr = r.getframerate()
        x = np.frombuffer(r.readframes(r.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    return resample(x, sr, SR)


def resample(x, sr_in, sr_out):
    """FFT resample (drops everything above the new nyquist, so no aliasing)."""
    if sr_in == sr_out:
        return x
    n_out = int(round(len(x) * sr_out / sr_in))
    X = np.fft.rfft(x)
    Y = np.zeros(n_out // 2 + 1, dtype=complex)
    k = min(len(X), len(Y))
    Y[:k] = X[:k]
    return (np.fft.irfft(Y, n_out) * n_out / len(x)).astype(np.float32)


def pink(n, rng):
    """1/f noise, unit rms."""
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(len(X))
    X[1:] /= np.sqrt(f[1:])
    X[0] = 0
    y = np.fft.irfft(X, n)
    return (y / (np.sqrt(np.mean(y ** 2)) + 1e-9)).astype(np.float32)


def room_bed(n, rng):
    """Background noise for one clip: pink noise + fan tone + 60 Hz mains hum with harmonics."""
    t = np.arange(n) / SR
    fan_f = rng.uniform(90, 180)
    hum = sum(a * np.sin(2 * np.pi * 60 * h * t + rng.uniform(0, 6.3)) for h, a in [(1, 1.0), (2, 0.5), (3, 0.3)])
    fan = np.sin(2 * np.pi * fan_f * t) * (1 + 0.2 * np.sin(2 * np.pi * 0.5 * t))
    y = pink(n, rng) + 0.3 * hum + 0.2 * fan
    return (y / np.sqrt(np.mean(y ** 2))).astype(np.float32)


def reverb(x, rt60, rng):
    """Toy room: exponentially decaying noise impulse response."""
    n = int(rt60 * SR)
    ir = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / n)
    ir[0] = 1.0
    y = np.fft.irfft(np.fft.rfft(x, len(x) + n) * np.fft.rfft(ir, len(x) + n))[:len(x)]
    return (y / (np.max(np.abs(y)) + 1e-9) * np.max(np.abs(x))).astype(np.float32)


def place(speech, n, rng, at=None):
    """Put speech into a clip of n samples, random offset unless given."""
    out = np.zeros(n, dtype=np.float32)
    speech = speech[:n]
    off = at if at is not None else int(rng.integers(0, max(1, n - len(speech))))
    out[off:off + len(speech)] = speech[:n - off]
    return out


def augment(speech, n, rng, at=None):
    """Distance (gain), room echo and background noise at a random SNR. Returns the clip and what was done."""
    rt60 = float(rng.uniform(0.15, 0.6))
    dist_db = float(rng.uniform(-18, 0))           # 0 dB = close talk, -18 dB = across the room
    snr_db = float(rng.uniform(5, 30))
    s = reverb(speech, rt60, rng) * 10 ** (dist_db / 20)
    clip = place(s, n, rng, at)
    p_s = np.mean(s ** 2) + 1e-12
    noise = room_bed(n, rng) * np.sqrt(p_s / 10 ** (snr_db / 10))
    y = clip + noise
    peak = np.max(np.abs(y))
    if peak > 0.99:
        y = y / peak * 0.99
    return y, {"rt60_s": round(rt60, 2), "distance_db": round(dist_db, 1), "snr_db": round(snr_db, 1)}


def save(path, x):
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def room_noise(voice, minutes, rng, n_speakers):
    """Long room noise file, made in 10 s blocks: noise bed, sometimes a click or distant talk. No 'marvin' in it."""
    blocks = []
    for _ in range(int(minutes * 6)):
        n = 10 * SR
        y = room_bed(n, rng) * 0.01 * rng.uniform(0.5, 2.0)
        if rng.random() < 0.3:                      # door, cup, keyboard click
            i = int(rng.integers(0, n - 800))
            y[i:i + 800] += rng.standard_normal(800).astype(np.float32) * np.exp(-np.arange(800) / 120) * 0.2
        if rng.random() < 0.25:                     # someone talking further away
            s = tts(voice, str(rng.choice(DISTRACT)), int(rng.integers(n_speakers)), float(rng.uniform(0.9, 1.2)))
            y += place(reverb(s, 0.5, rng) * 0.05, n, rng)
        blocks.append(y)
    return np.concatenate(blocks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="147_0")
    ap.add_argument("--voice", default="data/raw/tts_voices/en_US-libritts_r-medium.onnx")
    ap.add_argument("--out", default=None, help="default data/own/placeholder_<prefix>")
    ap.add_argument("--n_wake", type=int, default=30)
    ap.add_argument("--n_neg", type=int, default=5, help="per hard negative word")
    ap.add_argument("--n_cmd", type=int, default=10, help="per phrase")
    ap.add_argument("--n_session", type=int, default=13)
    ap.add_argument("--noise_minutes", type=float, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out or f"data/own/placeholder_{args.prefix}")
    rng = np.random.default_rng(args.seed)
    voice = load_voice(args.voice)
    n_spk = voice.config.num_speakers
    rows, p = [], args.prefix

    def add(rel, x, text, kind, expected, aug, spk, action="none", obj="none", loc="none"):
        save(out / rel, x)
        rows.append({"path": rel, "action": action, "object": obj, "location": loc, "text": text, "kind": kind,
                     "expected": expected, "tts_speaker": spk, **aug, "source": "synthetic_piper_tts"})

    for i in range(args.n_wake):
        spk = int(rng.integers(n_spk))
        y, aug = augment(tts(voice, "Marvin.", spk, float(rng.uniform(0.8, 1.2))), SR, rng)
        add(f"wake/{p}_wake_{i:03d}.wav", y, "marvin", "wake", "wake", aug, spk)
    for word in NEG_WORDS:
        for i in range(args.n_neg):
            spk = int(rng.integers(n_spk))
            y, aug = augment(tts(voice, word.capitalize() + ".", spk, float(rng.uniform(0.8, 1.2))), SR, rng)
            add(f"wake_neg/{p}_neg_{word}_{i:03d}.wav", y, word, "wake_negative", "no_wake", aug, spk)
    k = 0
    for text, action, obj, loc, expected in PHRASES:
        for _ in range(args.n_cmd):
            spk = int(rng.integers(n_spk))
            y, aug = augment(tts(voice, text.capitalize() + ".", spk, float(rng.uniform(0.85, 1.2))), 4 * SR, rng)
            add(f"cmd/{p}_cmd_{k:04d}.wav", y, text, "command", expected, aug, spk, action, obj, loc)
            k += 1
    for i in range(args.n_session):
        text, action, obj, loc, expected = PHRASES[i % len(PHRASES)]
        spk = int(rng.integers(n_spk))
        s = np.concatenate([tts(voice, "Marvin.", spk, 1.0), np.zeros(int(0.6 * SR), np.float32),
                            tts(voice, text.capitalize() + ".", spk, 1.0)])
        y, aug = augment(s, 6 * SR, rng, at=int(0.5 * SR))
        add(f"session/{p}_session_{i:03d}.wav", y, "marvin, " + text, "session", expected, aug, spk, action, obj, loc)

    noise = room_noise(voice, args.noise_minutes, rng, n_spk)
    add(f"noise/{p}_room_noise.wav", noise, "", "room_noise", "no_wake",
        {"rt60_s": "", "distance_db": "", "snr_db": ""}, "", )

    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (out / "PLACEHOLDER_README.txt").write_text(
        "SYNTHETIC PLACEHOLDER AUDIO made by data/make_placeholder_audio.py (Piper TTS + simulated room).\n"
        "For building and testing code only. Never report numbers from these files as results.\n"
        "Replace with real recordings (same names, same manifest columns) and rerun the evaluation.\n",
        encoding="utf-8")
    kinds = {}
    for r in rows:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    print(f"wrote {len(rows)} files to {out}: {kinds}, room noise {len(noise) / SR / 60:.1f} min")


if __name__ == "__main__":
    main()
