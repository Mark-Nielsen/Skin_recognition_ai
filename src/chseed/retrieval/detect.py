"""Fase 4 – detektion af våben/kniv/handske og query-crop.

Grounding DINO tiny. Routeren bruger prompten fra config ("a weapon."), specialisterne deres egen
pr. kind ("a rifle.", "a knife.", "a glove." …). Brug én frase pr. prompt: med flere fraser
("a gun. a knife. a glove.") fandt detektoren intet på de rigtige screenshots.
Højeste box med score > threshold, udvidet 5 % og klippet til billedet. Ingen detektion → hele
billedet (auto_crop=False). En crop-box fra brugeren overstyrer altid detektoren. Modellen loades lazy.
"""
from __future__ import annotations

import numpy as np

from chseed.config import DetectorCfg
from chseed.io import expand_box

DETECT_EXPAND = 0.05


class WeaponDetector:
    def __init__(self, cfg: DetectorCfg, device: str = "cpu"):
        self.cfg = cfg
        self.device = device
        self._model = None
        self._proc = None

    def _load(self) -> None:
        if self._model is None:
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
            self._proc = AutoProcessor.from_pretrained(self.cfg.model)
            # eager-attention: fused SDPA fejler på ROCm (gfx1201) under Windows
            self._model = AutoModelForZeroShotObjectDetection.from_pretrained(
                self.cfg.model, attn_implementation="eager").to(self.device).eval()

    def detect(self, rgb: np.ndarray, prompt: str | None = None) -> tuple[tuple[float, float, float, float] | None, float]:
        """Returnér (box (x0, y0, x1, y1) i pixels | None, score). prompt=None → config'ens prompt."""
        import torch
        from PIL import Image

        self._load()
        h, w = rgb.shape[:2]
        inputs = self._proc(images=Image.fromarray(rgb), text=prompt or self.cfg.prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self._model(**inputs)
        res = self._proc.post_process_grounded_object_detection(
            out, inputs["input_ids"], threshold=self.cfg.threshold, text_threshold=self.cfg.threshold,
            target_sizes=[(h, w)])[0]
        if len(res["scores"]) == 0:
            return None, 0.0
        i = int(res["scores"].argmax())
        return tuple(float(v) for v in res["boxes"][i].tolist()), float(res["scores"][i])


def query_crop(rgb: np.ndarray, detector: WeaponDetector | None = None,
               user_crop: tuple[int, int, int, int] | None = None, prompt: str | None = None) -> tuple[np.ndarray, dict]:
    """Beskær query. user_crop = (x, y, w, h) i originale pixels og overstyrer detektoren."""
    H, W = rgb.shape[:2]
    if user_crop is not None:
        x, y, w, h = user_crop
        x0, y0, x1, y1 = max(0, int(x)), max(0, int(y)), min(W, int(x + w)), min(H, int(y + h))
        if x1 - x0 < 2 or y1 - y0 < 2:
            raise ValueError("Ugyldig crop")
        return rgb[y0:y1, x0:x1], {"box": [x0, y0, x1 - x0, y1 - y0], "auto_crop": False, "source": "user"}
    if detector is not None:
        box, score = detector.detect(rgb, prompt)
        if box is not None:
            x0, y0, x1, y1 = expand_box(box, DETECT_EXPAND, W, H)
            return rgb[y0:y1, x0:x1], {"box": [x0, y0, x1 - x0, y1 - y0], "auto_crop": True,
                                      "source": "detector", "score": score, "prompt": prompt or detector.cfg.prompt}
    return rgb, {"box": [0, 0, W, H], "auto_crop": False, "source": "full"}


RifleDetector = WeaponDetector  # bagudkompatibelt navn
