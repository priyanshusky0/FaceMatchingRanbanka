"""Person detection behind a swappable interface.

RF-DETR Nano (Apache-2.0).
"""
from __future__ import annotations

import threading
from functools import lru_cache
from typing import Protocol

import numpy as np

from crossmatch.config import get_settings

COCO_PERSON_RFDETR = 1  # rfdetr's COCO map uses 1 for "person"


class PersonDetector(Protocol):
    name: str
    version: str

    def detect(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Return an (N, 5) float array: x0, y0, x1, y1, confidence in frame pixel coordinates."""
        ...


def pick_device(pref: str = "auto") -> str:
    import torch

    if pref != "auto":
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class RFDETRDetector:
    def __init__(self, variant: str = "nano", threshold: float = 0.45, device: str = "auto"):
        import logging

        import rfdetr

        logging.getLogger("rf-detr").setLevel(logging.WARNING)
        s = get_settings()
        cls = {"nano": rfdetr.RFDETRNano, "small": rfdetr.RFDETRSmall}[variant]
        weights = s.models_dir / f"rf-detr-{variant}.pth"
        if not weights.exists():
            raise FileNotFoundError(f"{weights} missing — run scripts/download_models.py")
        self.device = pick_device(device)
        self.model = cls(pretrain_weights=str(weights), device=self.device)
        self.threshold = threshold
        self.name = f"RF-DETR-{variant.capitalize()}"
        self.version = f"rfdetr {rfdetr.__version__ if hasattr(rfdetr, '__version__') else ''}".strip()
        self._lock = threading.Lock()

    def detect(self, frame_bgr: np.ndarray) -> np.ndarray:
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        with self._lock:
            d = self.model.predict(rgb, threshold=self.threshold, include_source_image=False)
        if len(d) == 0:
            return np.zeros((0, 5), np.float32)
        keep = d.class_id == COCO_PERSON_RFDETR
        return np.concatenate([d.xyxy[keep], d.confidence[keep, None]], axis=1).astype(np.float32)


@lru_cache
def get_person_detector() -> PersonDetector:
    s = get_settings()
    kind = str(s.get("detection.person_detector", "rfdetr_nano"))
    thr = float(s.get("detection.person_threshold", 0.45))
    if kind.startswith("rfdetr_"):
        return RFDETRDetector(kind.split("_", 1)[1], thr, str(s.get("detection.device", "auto")))
    raise ValueError(f"unknown person detector {kind}")
