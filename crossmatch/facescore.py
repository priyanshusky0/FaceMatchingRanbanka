"""Per-face quality and reliability (High / Medium / Low). Only High and Medium faces are used for matching."""
from __future__ import annotations

from typing import Any, Optional

import numpy as np

from crossmatch import flags as fl
from crossmatch.config import get_settings
from crossmatch.quality import QualityParams, compute_components, weighted_total


def _params() -> QualityParams:
    s = get_settings()
    return QualityParams(float(s.get("quality.sharpness_ref", 120)), float(s.get("quality.ied_low_px", 20)),
                         float(s.get("quality.ied_good_px", 60)), float(s.get("quality.pose_falloff_deg", 45)))


def head_crop(frame: np.ndarray, bbox: np.ndarray) -> np.ndarray:
    """Head and headwear, without shoulders (clothing confuses the helmet/cap prompts)."""
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = bbox
    bw, bh, cx = x1 - x0, y1 - y0, (x0 + x1) / 2
    X0, X1 = int(max(0, cx - 0.8 * bw)), int(min(w, cx + 0.8 * bw))
    Y0, Y1 = int(max(0, y0 - 0.7 * bh)), int(min(h, y1 + 0.08 * bh))
    return frame[Y0:Y1, X0:X1].copy()


def prepare(frame: np.ndarray, face: Any, aligned: Optional[np.ndarray], crop: np.ndarray) -> dict[str, Any]:
    x0, y0, x1, y1 = (int(round(v)) for v in face.bbox)
    H, W = frame.shape[:2]
    tight = frame[max(0, y0):min(H, y1), max(0, x0):min(W, x1)]
    comp = compute_components(tight if tight.size else crop, aligned, face.landmarks, float(face.score), _params())
    geo = fl.geometric_flags(comp, face.bbox, face.landmarks, (W, H), aligned is not None)
    return {"comp": comp, "geo": geo, "face_img": crop, "head_img": head_crop(frame, face.bbox)}


def finalize(items: list[tuple[dict[str, Any], dict[str, Any]]]) -> None:
    """items: (face record to fill, prepared dict). Runs CLIP on the batch."""
    if not items:
        return
    weights = {k: float(v) for k, v in (get_settings().get("quality.weights") or {}).items()}
    flagger = fl.get_flagger()
    if flagger is None:  # without it, backs of heads and masked faces would count as good faces
        raise RuntimeError(f"Face-visibility model could not be loaded: {fl.flagger_status()['error']}")
    probs = flagger.probabilities([p["face_img"] for _, p in items], [p["head_img"] for _, p in items])
    for (rec, prep), pr in zip(items, probs):
        flags = {**{k: float(v) for k, v in pr.items()}, **prep["geo"]}
        comp = dict(prep["comp"])
        comp["occlusion"] = fl.occlusion_score(flags)
        level, reason = fl.reliability(flags, comp, True)
        rec.update(quality=weighted_total(comp, weights), reliability=level, reason=reason)
