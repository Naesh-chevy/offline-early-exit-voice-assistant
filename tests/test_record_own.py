import argparse
import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

# data/ is not a package, so load the script by path
_spec = importlib.util.spec_from_file_location("record_own", Path(__file__).parents[1] / "data" / "record_own.py")
ro = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ro)


def args_for(tmp_path, **kw):
    a = dict(speaker="zoya", what="all", n_wake=2, n_cmd=1, device=None,
             own_dir=str(tmp_path / "own"), manifest=str(tmp_path / "prepared" / "fsc_own.csv"))
    a.update(kw)
    return argparse.Namespace(**a)


def fake_rec(seconds, device=None):
    """A tone burst in the middle of the clip, so loudest_window has something to find."""
    n = int(seconds * ro.SR)
    w = np.zeros(n, dtype=np.float32)
    w[n // 2 - 2000:n // 2 + 2000] = 0.3 * np.sin(np.arange(4000) / 5)
    return w


def keys(*ks):
    it = iter(ks)
    return lambda prompt: next(it)


def test_loudest_window_keeps_the_word():
    w = fake_rec(2.0)
    out = ro.loudest_window(w, 16000)
    assert len(out) == 16000 and np.abs(out).sum() == pytest.approx(np.abs(w).sum(), rel=1e-5)
    assert len(ro.loudest_window(np.ones(100, np.float32), 16000)) == 16000     # short clips are padded


def test_manifest_has_the_fsc_test_columns_first(tmp_path):
    a = args_for(tmp_path, what="cmd")
    n = ro.run(a, rec=fake_rec, inp=keys(*[""] * len(ro.PHRASES)), out=lambda *x: None)
    assert n == len(ro.PHRASES)
    with open(a.manifest, newline="") as f:
        header = next(csv.reader(f))
    assert header[:5] == ["path", "action", "object", "location", "text"]
    rows = list(csv.DictReader(open(a.manifest, newline="")))
    assert [r["text"] for r in rows] == [p[0] for p in ro.PHRASES]
    first = rows[0]
    assert first["path"].endswith("own/zoya/000.wav") and first["speaker"] == "zoya"
    assert (first["action"], first["object"], first["location"]) == ("activate", "lights", "none")
    wave, sr = sf.read(first["path"])
    assert sr == 16000 and wave.ndim == 1 and len(wave) == 64000
    living = [r for r in rows if r["text"] == "turn on the living room lights"][0]
    assert living["expected"] == "act_not_in_fsc"
    assert {r["expected"] for r in rows if r["object"] in ("heat", "music") or r["location"] == "washroom"} == \
        {"ignore_no_device"}


def test_wake_clips_are_one_second_in_the_wake_folder(tmp_path):
    a = args_for(tmp_path, what="wake")
    ro.run(a, rec=fake_rec, inp=keys("", ""), out=lambda *x: None)
    files = sorted((tmp_path / "own" / "wake").glob("*.wav"))
    assert [f.name for f in files] == ["zoya_000.wav", "zoya_001.wav"]
    assert len(sf.read(files[0])[0]) == 16000
    assert not Path(a.manifest).exists()          # wake clips do not go in the command manifest


def test_redo_replaces_the_last_clip_and_its_row(tmp_path):
    a = args_for(tmp_path, what="cmd")
    ro.run(a, rec=fake_rec, inp=keys("", "r", "", "", "q"), out=lambda *x: None)   # redo phrase 1, then phrase 2
    rows = list(csv.DictReader(open(a.manifest, newline="")))
    assert len(rows) == 2 and [r["text"] for r in rows] == [p[0] for p in ro.PHRASES[:2]]
    assert sorted(p.name for p in (tmp_path / "own" / "zoya").glob("*.wav")) == ["000.wav", "001.wav"]


def test_second_run_resumes_and_skip_moves_on(tmp_path):
    a = args_for(tmp_path, what="cmd")
    ro.run(a, rec=fake_rec, inp=keys("", "", "q"), out=lambda *x: None)
    ro.run(a, rec=fake_rec, inp=keys("s", "", "q"), out=lambda *x: None)   # skips phrase 3, records phrase 4
    rows = list(csv.DictReader(open(a.manifest, newline="")))
    assert [r["text"] for r in rows] == [ro.PHRASES[i][0] for i in (0, 1, 3)]
    assert rows[-1]["path"].endswith("002.wav")      # numbers count files, not phrases
    # a third run still offers the skipped phrase
    todo = ro.plan("cmd", 0, 1, "zoya", rows, Path(a.own_dir))
    assert todo[0][1] == ro.PHRASES[2][0]


def test_speakers_do_not_mix(tmp_path):
    ro.run(args_for(tmp_path, what="cmd"), rec=fake_rec, inp=keys("", "q"), out=lambda *x: None)
    b = args_for(tmp_path, what="cmd", speaker="jaideep")
    ro.run(b, rec=fake_rec, inp=keys("", "q"), out=lambda *x: None)
    rows = list(csv.DictReader(open(b.manifest, newline="")))
    assert [(r["speaker"], Path(r["path"]).name) for r in rows] == [("zoya", "000.wav"), ("jaideep", "000.wav")]


def test_every_phrase_label_is_a_real_fsc_label():
    # the label map from the v0.1 release (fsc_labels.json), so eval_exits can score every clip we record
    fsc = {"action": ["activate", "bring", "change language", "deactivate", "decrease", "increase"],
           "object": ["Chinese", "English", "German", "Korean", "heat", "juice", "lamp", "lights", "music",
                      "newspaper", "none", "shoes", "socks", "volume"],
           "location": ["bedroom", "kitchen", "none", "washroom"]}
    for _, action, obj, loc, _ in ro.PHRASES:
        assert action in fsc["action"] and obj in fsc["object"] and loc in fsc["location"]
