import copy

import pytest
import yaml
from pydantic import ValidationError

from chseed.config import REPO_ROOT, Config, load_config


def _raw():
    return yaml.safe_load((REPO_ROOT / "configs/default.yaml").read_text(encoding="utf-8"))


def test_default_config_loads_and_resolves_paths():
    cfg = load_config("configs/default.yaml")
    assert cfg.resolve(cfg.data.root) == REPO_ROOT / "Learning data" / "AK-47_Case_Hardened"
    assert cfg.resolve(REPO_ROOT).is_absolute()


def test_hue_above_15_rejected():
    raw = copy.deepcopy(_raw())
    raw["augment"]["color"]["hue_max_deg"] = 20
    with pytest.raises(ValidationError):
        Config.model_validate(raw)


def test_input_size_must_be_divisible_by_14():
    raw = copy.deepcopy(_raw())
    raw["model"]["input_size"] = 450
    with pytest.raises(ValidationError):
        Config.model_validate(raw)
