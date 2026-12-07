import csv

import numpy as np
import pytest

from src.encoder.paired_test import compare, load_side, main, mcnemar


def clip(path, decision="act", correct=1, ex=3, **extra):
    return {"path": path, "decision": decision, "intent_correct": str(correct), "exit": str(ex), **extra}


def side(rows):
    return {r["path"]: r for r in rows}


def test_mcnemar_known_values():
    a = np.zeros(10)
    b = np.ones(10)
    assert mcnemar(a, b) == (0, 10, pytest.approx(2 / 1024))     # 10 out of 10 one way: 2 * 0.5^10
    a = np.array([1] * 5 + [0] * 5)
    assert mcnemar(a, 1 - a)[2] == 1.0                             # 5 vs 5 is a perfect tie
    assert mcnemar(a, a) == (0, 0, 1.0)                            # never disagree, nothing to test


def test_same_system_gives_zero_diff():
    rows = [clip(f"c{i}", correct=i % 3 != 0) for i in range(60)]
    for r in compare(side(rows), side(rows), lam=10, n_boot=200):
        assert r["diff_b_minus_a"] == 0 and r["ci_lo"] == 0 and r["ci_hi"] == 0
        if r["metric"] in ("wrong", "reject"):
            assert r["mcnemar_p"] == 1.0


def test_b_fixes_wrong_actions():
    # a acts wrong on the first 30 of 200 clips, b rejects those 30 instead
    a = [clip(f"c{i}", correct=0 if i < 30 else 1) for i in range(200)]
    b = [clip(f"c{i}", decision="reject" if i < 30 else "act") for i in range(200)]
    res = {r["metric"]: r for r in compare(side(a), side(b), lam=10, n_boot=500)}
    assert res["wrong"]["a"] == pytest.approx(0.15) and res["wrong"]["b"] == 0
    assert res["wrong"]["only_a"] == 30 and res["wrong"]["mcnemar_p"] < 1e-6
    assert res["wrong"]["ci_hi"] < 0                 # the whole CI says b is better
    assert res["reject"]["diff_b_minus_a"] == pytest.approx(0.15)
    # lam 10: a costs 10 * 0.15 = 1.5, b costs 0.15
    assert res["cost"]["diff_b_minus_a"] == pytest.approx(-1.35)


def test_different_clips_refused():
    with pytest.raises(ValueError, match="different clips"):
        compare(side([clip("x")]), side([clip("y")]), lam=5, n_boot=10)


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_load_side_filters_and_catches_doubles(tmp_path):
    f = tmp_path / "per_clip.csv"
    write(f, [clip("x", policy="early_reject", **{"lambda": "10"}), clip("x", policy="full_reject", **{"lambda": "10"})])
    assert load_side(f, ["policy=full_reject"])["x"]["policy"] == "full_reject"
    with pytest.raises(ValueError, match="matches twice"):
        load_side(f, ["lambda=10"])
    with pytest.raises(ValueError, match="no column"):
        load_side(f, ["seed=1"])


def test_main_writes_csv(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rows = [clip(f"c{i}", correct=int(i > 3), policy=p) for p in ("early_reject", "full_reject") for i in range(20)]
    write(tmp_path / "per_clip.csv", rows)
    out = main(["--a", "per_clip.csv", "--a_where", "policy=early_reject", "--b_where", "policy=full_reject",
                "--lam", "10", "--n_boot", "100", "--name", "t"])
    got = list(csv.DictReader(open(out / "paired.csv")))
    assert [r["metric"] for r in got] == ["wrong", "reject", "exit", "cost"]
    assert got[0]["b_where"] == "policy=full_reject" and "git_hash" in got[0]
