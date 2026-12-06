import csv

import numpy as np
import pytest
import soundfile as sf
import torch
import yaml

from src.wakeword.export import export_wakeword_int8
from src.wakeword.model import DSCNN, fold_bn
from src.wakeword.sweep import (NOT, fa_counts, main, max_per_clip, pick_operating_point, sweep_rows,
                                thresholds)


def test_thresholds_cover_0_1_to_0_95():
    t = thresholds()
    assert t[0] == 0.1 and t[-1] == 0.95 and len(t) == 18


def test_fa_events_merge_back_to_back_windows_but_not_across_files():
    p = np.array([0.9, 0.9, 0.1, 0.9, 0.9, 0.9])
    fid = np.array([0, 0, 0, 0, 1, 1])        # the last two hits are in a new file, so a new event
    assert fa_counts(p, fid, 0.5) == (5, 3)
    assert fa_counts(p, fid, 0.95) == (0, 0)


def test_clip_wakes_if_any_window_fires():
    probs = np.array([0.1, 0.8, 0.2, 0.3])
    owner = np.array([0, 0, 1, 1])
    assert max_per_clip(probs, owner, 2).tolist() == pytest.approx([0.8, 0.3])


def make_rows(room=True):
    sc = {"probs": np.array([0.95, 0.7, 0.4, 0.05, 0.3, 0.6]), "labels": [True, True, True, False, False, False]}
    noise = {"probs": np.linspace(0, 0.9, 3600), "file_id": np.zeros(3600, int), "secs": 3600.0}
    noises = {"sc_noise": noise}
    if room:
        noises["room_noise"] = {"probs": np.full(7200, 0.2), "file_id": np.zeros(7200, int), "secs": 7200.0}
    return sweep_rows(thresholds(), sc, noises, np.array([0.9, 0.2]), None)


def test_rows_move_the_right_way_as_the_threshold_rises():
    rows = make_rows()
    frr = [r["sc_false_reject_rate"] for r in rows]
    fa = [r["sc_noise_fa_windows_per_hour"] for r in rows]
    assert frr == sorted(frr) and fa == sorted(fa, reverse=True)
    assert all(r["own_neg_false_accept_rate"] == NOT for r in rows)
    assert rows[0]["own_false_reject_rate"] == 0.0 and rows[-1]["own_false_reject_rate"] == 1.0
    assert [r["own_false_reject_rate"] for r in rows if r["threshold"] == 0.5] == [0.5]


def test_operating_point_uses_room_noise_when_given():
    rows = make_rows(room=True)
    i, why = pick_operating_point(rows, max_fa=1.0)
    # room noise is flat 0.2, so every threshold from 0.2 up has zero false accepts there,
    # and the lowest false reject rate among those is at the smallest such threshold
    assert rows[i]["threshold"] == 0.2 and "room_noise" in why


def test_operating_point_falls_back_to_sc_noise():
    rows = make_rows(room=False)
    i, why = pick_operating_point(rows, max_fa=1.0)
    assert rows[i]["sc_noise_fa_events_per_hour"] <= 1.0 and "sc_noise" in why
    assert all(r["sc_noise_fa_events_per_hour"] > 1.0 for r in rows[:i])


@pytest.fixture(scope="module")
def tiny_int8_model(tmp_path_factory):
    torch.manual_seed(0)
    m = fold_bn(DSCNN((8, 8)).eval())   # export wants batchnorm folded, like train.py
    path = str(tmp_path_factory.mktemp("sw") / "ww.tflite")
    rng = np.random.default_rng(0)
    export_wakeword_int8(m, [rng.normal(0, 1, (80, 100)).astype(np.float32) for _ in range(20)], path)
    return path


def test_end_to_end_writes_csv_plot_and_choice(tiny_int8_model, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(1)
    (tmp_path / "wake").mkdir()
    for i in range(3):
        sf.write(tmp_path / "wake" / f"zoya_{i:03d}.wav", rng.normal(0, 0.1, 16000).astype(np.float32), 16000)
    sf.write(tmp_path / "room.wav", rng.normal(0, 0.01, 16000 * 20).astype(np.float32), 16000)
    cfg = yaml.safe_load(open(__file__.replace("tests/test_wakeword_sweep.py", "configs/train_wakeword.yaml")))
    cfg["noise_dir"] = str(tmp_path / "no_such_dir")
    yaml.safe_dump(cfg, open(tmp_path / "ww.yaml", "w"))
    out = main(["--config", str(tmp_path / "ww.yaml"), "--model", tiny_int8_model, "--sc_test", "missing.csv",
                "--noise_wav", str(tmp_path / "room.wav"), "--own_wake", str(tmp_path / "wake")])
    rows = list(csv.DictReader(open(out / "sweep.csv")))
    assert len(rows) == 18 and sum(int(r["chosen"]) for r in rows) == 1
    assert rows[0]["sc_false_reject_rate"] == NOT and rows[0]["room_noise_fa_events_per_hour"] != NOT
    assert rows[0]["n_own_wake_clips"] == "3" and float(rows[0]["room_noise_seconds"]) == pytest.approx(20.0)
    assert "git_hash" in rows[0]
    assert (out / "chosen.txt").read_text().startswith("chosen threshold:")
