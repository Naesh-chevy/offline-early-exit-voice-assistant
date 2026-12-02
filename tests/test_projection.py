import csv

import yaml

from src.measure.bench_exits import OFF, read_manifest, systems
from src.measure.project_pi4 import attach_measured, encoder_macs


def test_macs_match_quads_paper_at_30s():
    cfg = yaml.safe_load(open("configs/train_encoder.yaml"))
    m30 = encoder_macs(cfg, 30)["full"] / 1e9
    assert abs(m30 - 18.48) < 0.05          # QUADS Table 1, Whisper tiny sized student on FSC
    m = encoder_macs(cfg)
    assert m["positions"] == 200
    assert m["seg1"] + m["seg2"] + m["seg3"] == m["full"]


def test_manifest_written_on_windows_still_reads(tmp_path):
    p = tmp_path / "manifest.csv"
    p.write_bytes("path,action,object,location,text\na.wav,activate,lights,none,Turn on the lights’\n"
                  .encode("cp1252"))
    rows = read_manifest(str(p))
    assert rows[0]["action"] == "activate" and rows[0]["text"].endswith("’")


def test_full_encoder_system_only_decides_at_last_exit():
    pol = {"act_thresh": [0.99, 0.99, 0.99], "reject_thresh": [0.9, 0.9, 1.0]}
    at, rt = systems(pol)["full_encoder_reject"]
    assert at[:2] == [OFF, OFF] and rt[:2] == [OFF, OFF] and at[2] == 0.99


def test_measured_pi_numbers_are_attached_only_for_pi4(tmp_path):
    for i, (target, ms) in enumerate([("pi4", 120.0), ("laptop", 13.0)]):
        d = tmp_path / f"run{i}"
        d.mkdir()
        with open(d / "bench.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["model", "p50_ms", "target"])
            w.writeheader()
            w.writerow({"model": f"{target}_bench_naive_fp32_s1", "p50_ms": ms, "target": target})
    rows = [{"item": "naive_fp32 encoder", "projected_central": 100.0},
            {"item": "seg1_int8", "projected_central": 40.0}]
    attach_measured(rows, str(tmp_path))
    assert rows[0]["measured_pi4"] == 120.0 and rows[0]["measured_over_central"] == 1.2
    assert rows[1]["measured_pi4"] == "not measured"
