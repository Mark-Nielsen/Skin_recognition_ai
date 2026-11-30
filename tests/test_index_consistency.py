import json

import pytest

from chseed.config import load_config
from chseed.retrieval.predict import IndexMismatchError, Predictor, ckpt_hash


def test_index_refuses_wrong_ckpt_hash(tmp_path):
    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"et checkpoint")
    idx = tmp_path / "index"
    idx.mkdir()
    (idx / "meta.json").write_text(json.dumps({"ckpt_hash": "forkert", "beta": 0.0}), encoding="utf-8")
    cfg = load_config("configs/default.yaml")
    with pytest.raises(IndexMismatchError):
        Predictor(cfg, ckpt, index_dir=idx, use_detector=False)


def test_ckpt_hash_changes_with_content(tmp_path):
    a, b = tmp_path / "a.pt", tmp_path / "b.pt"
    a.write_bytes(b"1")
    b.write_bytes(b"2")
    assert ckpt_hash(a) != ckpt_hash(b) and len(ckpt_hash(a)) == 16


def test_missing_index(tmp_path):
    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"x")
    with pytest.raises(FileNotFoundError):
        Predictor(load_config("configs/default.yaml"), ckpt, index_dir=tmp_path / "ingen", use_detector=False)
