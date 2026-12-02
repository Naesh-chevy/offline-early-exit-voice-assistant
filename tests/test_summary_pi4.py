import csv

import yaml

from src.measure.bench_exits import OFF, read_manifest, systems
from src.measure.summarize_pi4 import encoder_macs, summarize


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


def test_summary_uses_only_pi4_rows_and_compares_with_laptop(tmp_path):
    cols = ["model", "p50_ms", "p90_ms", "p99_ms", "peak_rss_mb", "temp_c", "governor", "energy_mj", "git_hash", "target"]
    runs = [("pi4", "naive_fp32", 1, 300.0), ("pi4", "naive_fp32", 2, 320.0), ("pi4", "naive_fp32", 3, 310.0),
            ("laptop", "naive_fp32", 1, 13.0), ("pi4", "wakeword_int8", 1, 2.0)]
    for i, (target, name, s, ms) in enumerate(runs):
        d = tmp_path / f"run{i}"
        d.mkdir()
        with open(d / "bench.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerow({"model": f"{target}_bench_{name}_s{s}", "p50_ms": ms, "p90_ms": ms, "p99_ms": ms,
                        "peak_rss_mb": 50, "temp_c": 60.0, "governor": "performance", "energy_mj": "not measured",
                        "git_hash": "abc", "target": target})
    rows, exits = summarize(str(tmp_path), yaml.safe_load(open("configs/train_encoder.yaml")))
    by = {r["model"]: r for r in rows}
    assert set(by) == {"naive_fp32", "wakeword_int8"} and exits == []
    n = by["naive_fp32"]
    assert n["sessions"] == 3 and n["p50_ms"] == 310.0 and n["p50_min_ms"] == 300.0 and n["p50_max_ms"] == 320.0
    assert n["laptop_p50_ms"] == 13.0 and n["pi4_over_laptop"] == round(310 / 13, 1)
    assert n["gmac_per_s"] == round(encoder_macs(yaml.safe_load(open("configs/train_encoder.yaml")))["full"] / 1e9 / 0.31, 2)
    assert by["wakeword_int8"]["gmac_per_s"] == "" and by["wakeword_int8"]["laptop_p50_ms"] == ""
