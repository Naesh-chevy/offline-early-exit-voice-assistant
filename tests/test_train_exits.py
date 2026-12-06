import os

import torch
import yaml

from src.encoder.train_exits import train_one


def tiny_cfg():
    cfg = yaml.safe_load(open("configs/train_encoder.yaml"))
    cfg["student"].update(d_model=32, n_layers=4, n_heads=2, ffn=64)   # 4 layers so exits 2, 3, 4 exist
    cfg["audio"]["window_s"] = 0.4
    return cfg


def heads_only(model):
    return {k: v.clone() for k, v in model.state_dict().items() if not k.startswith("enc.")}


def test_seed_changes_the_heads_and_same_seed_repeats(tmp_path, monkeypatch):
    # epochs=0 so this only checks the init, which is what the seed should change
    cfg = tiny_cfg()
    monkeypatch.chdir(tmp_path)
    os.makedirs("checkpoints")
    a = heads_only(train_one(cfg, 10, None, None, "cpu", 0, 0, "t"))
    b = heads_only(train_one(cfg, 10, None, None, "cpu", 0, 0, "t"))
    c = heads_only(train_one(cfg, 10, None, None, "cpu", 0, 1, "t"))
    assert a.keys() == c.keys() and len(a) > 0
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert any(not torch.equal(a[k], c[k]) for k in a)
