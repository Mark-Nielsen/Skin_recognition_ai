"""Indlæsning og validering af YAML-config.

Relative stier i config fortolkes relativt til repo-roden (ikke cwd), så
`data.root: "Learning data/AK-47_Case_Hardened"` virker uanset hvorfra en
kommando køres. Absolutte stier bruges uændret.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, field_validator

REPO_ROOT = Path(__file__).resolve().parents[2]
VIEWS = ("front", "back", "top")
HUE_HARD_LIMIT_DEG = 15.0


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DataCfg(_Strict):
    root: Path
    views: list[Literal["front", "back", "top"]] = list(VIEWS)
    parts: Path
    real_test_dir: Path
    backgrounds_dir: Path
    stickers_dir: Path


class PathsCfg(_Strict):
    artifacts: Path = Path("artifacts")


class AuditCfg(_Strict):
    mask_alpha_threshold: int = 127
    iou_min: float = 0.99
    info_std_threshold: float = 12.0
    contact_sheet_n: int = 16
    seed: int = 0


class ModelCfg(_Strict):
    backbone: str
    input_size: int
    embed_dim: int
    freeze_blocks: int

    @field_validator("input_size")
    @classmethod
    def _patch14(cls, v: int) -> int:
        if v % 14:
            raise ValueError("input_size skal være deleligt med 14 (DINOv2 patch-størrelse)")
        return v


class LossCfg(_Strict):
    type: Literal["subcenter_arcface"]
    s: float
    m: float
    subcenters: int


class TrainCfg(_Strict):
    iterations: int
    P: int
    K: int
    lr_backbone: float
    lr_head: float
    layer_decay: float
    weight_decay: float
    warmup: int
    amp: bool
    seed: int
    accum: int = 1               # gradient accumulation (effektiv batch = accum · P · K)
    grad_clip: float = 1.0
    ckpt_every: int = 2000
    val_every: int = 2000
    log_every: int = 50
    num_workers: int = -1        # -1 = antal kerner − 1


class FirstPersonCfg(_Strict):
    yaw_deg: tuple[float, float]
    pitch_deg: tuple[float, float]
    roll_deg: tuple[float, float]
    fov_deg: tuple[float, float]
    dist_gunlen: tuple[float, float]
    alt_side_prob: float


class ColorCfg(_Strict):
    hue_max_deg: float
    saturation: tuple[float, float]
    contrast: tuple[float, float]
    gamma: tuple[float, float]

    @field_validator("hue_max_deg")
    @classmethod
    def _hue_limit(cls, v: float) -> float:
        # Farvefordelingen ER identiteten: blå må aldrig kunne blive til guld.
        if not 0 <= v <= HUE_HARD_LIMIT_DEG:
            raise ValueError(f"hue_max_deg skal være i [0, {HUE_HARD_LIMIT_DEG}], fik {v}")
        return v


class OcclusionCfg(_Strict):
    sticker_prob: float
    holo_frac: float
    stattrak_prob: float
    hand_prob_fp: float
    hud_prob_fp: float


class AugmentCfg(_Strict):
    mode_probs: dict[Literal["first_person", "inspect", "part_crop"], float]
    first_person: FirstPersonCfg
    color: ColorCfg
    occlusion: OcclusionCfg


class RerankCfg(_Strict):
    enabled: bool
    matcher: Literal["lightglue", "loftr"]
    max_kp_query: int
    max_kp_ref: int
    cache: Literal["precomputed", "on_the_fly"]


class RetrievalCfg(_Strict):
    k: int
    tta_flip: bool
    rerank: RerankCfg


class DetectorCfg(_Strict):
    enabled: bool
    model: str
    prompt: str
    threshold: float


class WebCfg(_Strict):
    max_upload_mb: float
    max_megapixels: float
    min_side: int
    save_uploads: bool
    rate_limit_per_min: int
    conf_threshold: float
    cors_origins: list[str] = []


class Config(_Strict):
    data: DataCfg
    paths: PathsCfg = PathsCfg()
    audit: AuditCfg = AuditCfg()
    model: ModelCfg
    loss: LossCfg
    train: TrainCfg
    augment: AugmentCfg
    retrieval: RetrievalCfg
    detector: DetectorCfg
    web: WebCfg
    profiles: dict[str, dict] = {}
    profile: str | None = None

    def resolve(self, p: Path | str) -> Path:
        """Gør en config-sti absolut (relativ til repo-roden)."""
        p = Path(p)
        return p if p.is_absolute() else REPO_ROOT / p

    @property
    def artifacts(self) -> Path:
        return self.resolve(self.paths.artifacts)


def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: Path | str, profile: str | None = None) -> Config:
    """Indlæs config; `profile` (fx "low") flettes oven på fra `profiles:`-sektionen."""
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = REPO_ROOT / path
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return config_from_dict(raw, profile)


def config_from_dict(raw: dict, profile: str | None = None) -> Config:
    if profile:
        profiles = raw.get("profiles", {})
        if profile not in profiles:
            raise ValueError(f"Ukendt profil '{profile}' (findes: {list(profiles)})")
        raw = _deep_merge(raw, profiles[profile])
        raw["profile"] = profile
    return Config.model_validate(raw)
