import json

import pytest
import torch

from chseed.config import load_config
from chseed.retrieval.predict import IndexMismatchError, Specialist, ckpt_hash


def _cfg(tmp_path):
    cfg = load_config("configs/default.yaml")
    cfg.paths.artifacts = tmp_path
    return cfg


def test_index_refuses_wrong_ckpt_hash(tmp_path):
    cfg = _cfg(tmp_path)
    d = cfg.specialist_dir("karambit")
    d.mkdir(parents=True)
    (d / "best.pt").write_bytes(b"et checkpoint")
    (d / "index.json").write_text(json.dumps({"ckpt_hash": "forkert"}), encoding="utf-8")
    with pytest.raises(IndexMismatchError):
        Specialist(cfg, "karambit", torch.device("cpu"))


def test_ckpt_hash_changes_with_content(tmp_path):
    a, b = tmp_path / "a.pt", tmp_path / "b.pt"
    a.write_bytes(b"1")
    b.write_bytes(b"2")
    assert ckpt_hash(a) != ckpt_hash(b) and len(ckpt_hash(a)) == 16


def test_missing_index(tmp_path):
    cfg = _cfg(tmp_path)
    d = cfg.specialist_dir("karambit")
    d.mkdir(parents=True)
    (d / "best.pt").write_bytes(b"x")
    with pytest.raises(FileNotFoundError):
        Specialist(cfg, "karambit", torch.device("cpu"))


def test_index_valid_detects_stale_index(tmp_path):
    from chseed.retrieval.index import index_valid
    cfg = _cfg(tmp_path)
    d = cfg.specialist_dir("karambit")
    d.mkdir(parents=True)
    (d / "best.pt").write_bytes(b"v1")
    (d / "index.json").write_text(json.dumps({"ckpt_hash": ckpt_hash(d / "best.pt")}), encoding="utf-8")
    assert index_valid(cfg, "karambit")
    (d / "best.pt").write_bytes(b"v2")
    assert not index_valid(cfg, "karambit")
