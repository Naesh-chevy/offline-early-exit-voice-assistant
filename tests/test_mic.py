import time

import numpy as np
import pytest
import yaml

from src.audio.mic import EnergyVAD, MicStream, RingBuffer


def test_ring_keeps_newest_in_order():
    ring = RingBuffer(10)
    ring.write(np.arange(7))
    assert ring.read_last().tolist() == list(range(7))
    ring.write(np.arange(7, 14))  # wraps, 0..3 get overwritten
    assert ring.read_last().tolist() == list(range(4, 14))
    assert ring.read_last(3).tolist() == [11, 12, 13]


def test_ring_chunk_bigger_than_buffer():
    ring = RingBuffer(5)
    ring.write(np.arange(12))
    assert ring.read_last().tolist() == [7, 8, 9, 10, 11]


def test_ring_many_small_frames():
    ring = RingBuffer(100)
    for i in range(50):
        ring.write(np.full(7, i))
    got = ring.read_last()
    assert len(got) == 100
    assert got[-1] == 49  # newest frame is last


def test_vad_energy_and_hangover():
    vad = EnergyVAD(thresh=0.1, hangover=2)
    quiet = np.zeros(480, dtype=np.float32)
    loud = np.full(480, 0.5, dtype=np.float32)
    assert vad.update(quiet) is False
    assert vad.update(loud) is True
    assert vad.update(quiet) is True   # hangover 1
    assert vad.update(quiet) is True   # hangover 2
    assert vad.update(quiet) is False


@pytest.mark.device
def test_mic_records_one_second():
    with open("configs/device.yaml") as f:
        cfg = yaml.safe_load(f)["mic"]
    with MicStream(cfg) as mic:
        time.sleep(1.2)
        audio = mic.ring.read_last(cfg["sample_rate"])
    rms = float(np.sqrt(np.mean(audio ** 2)))
    assert len(audio) == cfg["sample_rate"]
    assert rms > 1e-5  # noise floor, a dead/muted mic gives exact zeros


def test_ring_clear_forgets_old_audio():
    ring = RingBuffer(10)
    ring.write(np.arange(8))
    ring.clear()
    assert len(ring.read_last()) == 0
    ring.write(np.array([5, 6]))
    assert ring.read_last().tolist() == [5, 6]


def test_vad_threshold_sits_above_room_hiss():
    from src.audio.mic import vad_threshold_from_noise
    rng = np.random.default_rng(0)
    hiss = (rng.standard_normal(16000) * 0.008).astype(np.float32)   # rms ~0.008, like the pi usb mic
    th = vad_threshold_from_noise(hiss, 480, base=0.01)
    assert 0.015 < th < 0.03
    assert vad_threshold_from_noise(np.zeros(16000, np.float32), 480, base=0.01) == 0.01   # never below config
    loud = (rng.standard_normal(16000) * 0.05).astype(np.float32)
    assert vad_threshold_from_noise(loud, 480, base=0.01) == 0.04                           # never above ceiling


def test_missing_microphone_gives_a_clear_message(monkeypatch):
    import pytest
    import sounddevice as sd

    from src.audio.mic import MicStream

    def no_device(*a, **k):
        raise sd.PortAudioError("Error querying device -1")
    monkeypatch.setattr(sd, "InputStream", no_device)
    mic = MicStream({"device_index": None, "sample_rate": 16000, "ring_seconds": 2.0, "frame_ms": 30,
                     "vad_energy_thresh": 0.01, "vad_hangover_frames": 10})
    with pytest.raises(SystemExit, match="no microphone found"):
        mic.__enter__()
