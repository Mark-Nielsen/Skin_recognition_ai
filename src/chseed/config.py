"""Indlæsning og validering af YAML-config.

Relative stier i config fortolkes relativt til repo-roden (ikke cwd), så
`data.root: "Learning data"` virker uanset hvorfra en kommando køres. Absolutte
stier bruges uændret.

Kataloget over skins (`configs/items.yaml`) indlæses i `Config.catalog`, så det
gemmes sammen med config'en i checkpoints.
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


View = Literal["front", "back", "top"]
Mode = Literal["first_person", "inspect", "part_crop"]


class DataCfg(_Strict):
    root: Path                     # mappe med <Skin>_Case_Hardened/{Front,Back,Top}/
    items: Path = Path("configs/items.yaml")
    views: list[View] = list(VIEWS)
    parts: Path                    # håndlavet AK-47-annotering (bruges via items.yaml)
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
    alt_side_prob: float = 0.15   # forældet: styres nu pr. kind i items.yaml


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
    mode_probs: dict[Mode, float] | None = None   # forældet: styres nu pr. kind i items.yaml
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


class RouterCfg(_Strict):
    """Skin-routeren: DINOv2-klassifikator over skins (kun de sidste blokke trænes)."""
    backbone: str = "vit_base_patch14_dinov2.lvd142m"
    input_size: int = 224
    train_blocks: int = 4
    iterations: int = 6000
    batch: int = 64
    lr_backbone: float = 1.0e-5
    lr_head: float = 1.0e-3
    weight_decay: float = 0.05
    warmup: int = 300
    label_smoothing: float = 0.1
    val_every: int = 1000
    num_workers: int = 10
    seed: int = 7


class SpecialistCfg(_Strict):
    """Specialister: én seed-model pr. skin (artifacts/specialists/<skin>/)."""
    init: Path | None = None     # warm start for nye specialister (backbone + kendte klassevægte)


class KindCfg(_Strict):
    first_person: Literal["box", "slab"]
    alt_side_prob: float
    stickers: bool
    stattrak: bool
    hands: bool
    star: bool
    mode_probs: dict[Mode, float]
    view_probs: dict[View, float]
    display_views: list[View]
    bevel: bool = False                # klinge med facetter (metal_tone) og klinge-udsnit
    poses: dict[View, list[tuple[float, float, float]]] = {}   # view → [(vægt, middel°, spredning°)]
    detect_prompt: str = "a weapon."   # specialistens detektor-prompt (én frase)


class ItemCfg(_Strict):
    id: str
    name: str
    folder: str
    kind: str
    parts: Path | None = None
    poses: dict[View, list[tuple[float, float, float]]] | None = None   # overstyrer kind.poses


class Catalog(_Strict):
    items: list[ItemCfg]
    kinds: dict[str, KindCfg]

    @field_validator("items")
    @classmethod
    def _unique(cls, v: list[ItemCfg]) -> list[ItemCfg]:
        ids = [i.id for i in v]
        if len(set(ids)) != len(ids):
            raise ValueError("item-id'er skal være unikke")
        return v

    def model_post_init(self, _ctx) -> None:
        for i in self.items:
            if i.kind not in self.kinds:
                raise ValueError(f"{i.id}: ukendt kind '{i.kind}'")

    def item(self, item_id: str) -> ItemCfg:
        for i in self.items:
            if i.id == item_id:
                return i
        raise KeyError(item_id)

    def kind(self, item_id: str) -> KindCfg:
        return self.kinds[self.item(item_id).kind]

    def poses(self, item_id: str) -> dict[View, list[tuple[float, float, float]]]:
        own = self.item(item_id).poses
        return self.kind(item_id).poses if own is None else own

    def display_name(self, item_id: str) -> str:
        it = self.item(item_id)
        return ("★ " if self.kinds[it.kind].star else "") + f"{it.name} | Case Hardened"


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
    router: RouterCfg = RouterCfg()
    specialist: SpecialistCfg = SpecialistCfg()
    catalog: Catalog | None = None
    profiles: dict[str, dict] = {}
    profile: str | None = None

    @property
    def items(self) -> Catalog:
        if self.catalog is None:
            raise RuntimeError("Config uden katalog (gammelt AK-47-checkpoint?) – brug configs/items.yaml")
        return self.catalog

    def resolve(self, p: Path | str) -> Path:
        """Gør en config-sti absolut (relativ til repo-roden)."""
        p = Path(p)
        return p if p.is_absolute() else REPO_ROOT / p

    @property
    def artifacts(self) -> Path:
        return self.resolve(self.paths.artifacts)

    def specialist_dir(self, item_id: str) -> Path:
        return self.artifacts / "specialists" / item_id

    @property
    def router_dir(self) -> Path:
        return self.artifacts / "router"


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
    if raw.get("catalog") is None and raw.get("data", {}).get("items"):
        p = Path(raw["data"]["items"])
        p = p if p.is_absolute() else REPO_ROOT / p
        if p.exists():
            with open(p, encoding="utf-8") as f:
                raw = {**raw, "catalog": yaml.safe_load(f)}
    return Config.model_validate(raw)
