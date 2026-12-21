"""Reliability flags: OpenCLIP zero-shot (prompt ensembles) on face + head crops, plus geometric rules.

Every flag gets a confidence in [0, 1]. CLIP flags: softmax(logit_scale · [sim(pos), sim(neg)]) with prompt
ensembles averaged in embedding space, then an optional per-flag Platt calibration (a·p + b → sigmoid) fitted on
labelled public face crops (flag_calibration.json). Geometric flags are 0/1 with the measured value
in the quality components.

Reliability: Low if any `low_if_any` flag fires, Medium if any `medium_if_any` fires, else High — with a one-line reason.
"""
from __future__ import annotations

import json
import math
import threading
from functools import lru_cache
from typing import Any, Optional, Sequence

import numpy as np

from crossmatch.config import get_settings

CLIP_FILE = "open_clip_vit_b32_laion2b.safetensors"
CALIBRATION_FILE = "flag_calibration.json"

# (crop used, positive prompts, negative prompts)
PROMPTS: dict[str, tuple[str, list[str], list[str]]] = {
    "mask": ("face", [
        "a CCTV photo of a person wearing a face mask", "a photo of a face covered by a surgical mask",
        "a photo of a person with a cloth covering mouth and nose", "a photo of a face with a scarf over the mouth"],
        ["a CCTV photo of a person's uncovered face", "a photo of a face with visible mouth and nose",
         "a close-up photo of a person's face"]),
    "helmet": ("head", [
        "a CCTV photo of a person wearing a motorcycle helmet", "a photo of a person wearing a full-face helmet",
        "a photo of a person wearing a crash helmet"],
        ["a CCTV photo of a person not wearing a helmet", "a photo of a person's bare head", "a photo of a person's head and hair"]),
    "cap": ("head", [
        "a CCTV photo of a person wearing a baseball cap", "a photo of a person wearing a cap with a brim",
        "a photo of a person wearing a hat"],
        ["a CCTV photo of a person with no hat", "a photo of a person's bare head and hair", "a photo of a person with uncovered hair"]),
    "sunglasses": ("face", [
        "a CCTV photo of a person wearing sunglasses", "a photo of a face with dark glasses covering the eyes",
        "a photo of a person wearing tinted shades"],
        ["a CCTV photo of a person with visible eyes", "a photo of a face without sunglasses", "a photo of a person wearing clear spectacles"]),
}
# Not an attribute but a sanity check: overhead/back-of-head views and objects (card readers!) get YuNet landmarks
# and plausible geometric "pose" on real ATM CCTV (ATMA-V dataset). This catches them.
PROMPTS["face_not_visible"] = ("face", [
    "a CCTV photo of the top of a person's head seen from directly above", "a photo of the back of a person's head",
    "a photo of hair seen from behind", "a photo of a machine part", "a photo of a wall or an object, no person"],
    ["a CCTV photo of a person's face with eyes, nose and mouth visible", "a close-up photo of a human face",
     "a photo of a person's face looking down"])
CLIP_FLAGS = list(PROMPTS)


class ClipFlagger:
    def __init__(self) -> None:
        import open_clip
        import torch

        s = get_settings()
        path = s.models_dir / CLIP_FILE
        if not path.exists():
            raise FileNotFoundError(f"{path} missing — run scripts/download_models.py")
        arch = str(s.get("flags.clip_model", "ViT-B-32"))
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(arch, pretrained=str(path))
        self.model.eval()
        self.torch = torch
        tok = open_clip.get_tokenizer(arch)
        self.text: dict[str, Any] = {}
        with torch.no_grad():
            for flag, (_, pos, neg) in PROMPTS.items():
                emb = []
                for group in (pos, neg):
                    t = self.model.encode_text(tok(group))
                    t = t / t.norm(dim=-1, keepdim=True)
                    m = t.mean(0)
                    emb.append(m / m.norm())
                self.text[flag] = torch.stack(emb)  # (2, d)
        self.scale = float(self.model.logit_scale.exp().item())
        self.name = f"OpenCLIP {arch} ({s.get('flags.clip_pretrained', 'laion2b_s34b_b79k')})"
        self._lock = threading.Lock()

    def encode(self, imgs_bgr: Sequence[np.ndarray]) -> Any:
        from PIL import Image

        torch = self.torch
        batch = torch.stack([self.preprocess(Image.fromarray(np.ascontiguousarray(im[:, :, ::-1]))) for im in imgs_bgr])
        with self._lock, torch.no_grad():
            f = self.model.encode_image(batch)
        return f / f.norm(dim=-1, keepdim=True)

    def probabilities(self, face_crops: Sequence[np.ndarray], head_crops: Sequence[np.ndarray], raw: bool = False) -> list[dict[str, float]]:
        if not face_crops:
            return []
        torch = self.torch
        ef, eh = self.encode(face_crops), self.encode(head_crops)
        cal = {} if raw else load_calibration()
        out: list[dict[str, float]] = [{} for _ in face_crops]
        for flag, (which, _, _) in PROMPTS.items():
            e = ef if which == "face" else eh
            logits = self.scale * (e @ self.text[flag].T)  # (n, 2)
            p = torch.softmax(logits, dim=-1)[:, 0].numpy()
            a, b = cal.get(flag, (1.0, 0.0))
            for i, v in enumerate(p):
                out[i][flag] = round(float(platt(float(v), a, b)), 3)
        return out


def platt(p: float, a: float, b: float) -> float:
    if a == 1.0 and b == 0.0:
        return p
    p = min(1 - 1e-6, max(1e-6, p))
    z = a * math.log(p / (1 - p)) + b
    return 1.0 / (1.0 + math.exp(-z))


@lru_cache
def _calibration_file() -> dict[str, Any]:
    p = get_settings().root / CALIBRATION_FILE
    return json.loads(p.read_text()) if p.exists() else {}


def load_calibration() -> dict[str, tuple[float, float]]:
    return {k: (float(v["a"]), float(v["b"])) for k, v in _calibration_file().get("platt", {}).items()}


def thresholds() -> dict[str, float]:
    """Config thresholds, overridden by calibrated ones from flag_calibration.json."""
    thr = {k: float(v) for k, v in (get_settings().get("flags.thresholds") or {}).items()}
    thr.update({k: float(v) for k, v in _calibration_file().get("thresholds", {}).items()})
    return thr


_flagger: Optional[ClipFlagger] = None
_flagger_error: Optional[str] = None


def get_flagger() -> Optional[ClipFlagger]:
    """CLIP flagger, or None if it cannot load (the UI then shows 'attribute flags unavailable')."""
    global _flagger, _flagger_error
    if _flagger is None and _flagger_error is None:
        try:
            _flagger = ClipFlagger()
        except Exception as e:  # noqa: BLE001
            _flagger_error = f"{type(e).__name__}: {e}"
    return _flagger


def flagger_status() -> dict[str, Any]:
    f = get_flagger()
    return {"available": f is not None, "model": f.name if f else None, "error": _flagger_error}


# ------------------------------------------------------------------------- geometric flags + reliability

def geometric_flags(comp: dict[str, float], bbox: Sequence[float], landmarks: np.ndarray, frame_wh: tuple[int, int],
                    aligned_ok: bool) -> dict[str, float]:
    s = get_settings()
    W, H = frame_wh
    edge = float(s.get("flags.partial_edge_px", 2))
    x0, y0, x1, y1 = bbox
    cut = x0 <= edge or y0 <= edge or x1 >= W - 1 - edge or y1 >= H - 1 - edge
    lm = np.asarray(landmarks).reshape(5, 2)
    lm_out = bool(((lm[:, 0] < x0 - 2) | (lm[:, 0] > x1 + 2) | (lm[:, 1] < y0 - 2) | (lm[:, 1] > y1 + 2)).any())
    pose_deg = math.hypot(comp.get("yaw_deg", 0.0), comp.get("pitch_deg", 0.0))
    return {
        "partial_face": 1.0 if (cut or lm_out or not aligned_ok) else 0.0,
        "low_resolution": 1.0 if comp.get("inter_eye_px", 0) < float(s.get("quality.ied_low_px", 20)) else 0.0,
        "too_small_for_id": 1.0 if comp.get("inter_eye_px", 0) < float(s.get("quality.ied_min_id_px", 12)) else 0.0,
        "motion_blur": 1.0 if comp.get("sharpness", 100) < float(s.get("flags.motion_blur_sharpness", 25)) else 0.0,
        "backlit": 1.0 if comp.get("illum_lr_asymmetry", 0) > float(s.get("flags.backlit_asymmetry", 0.35)) or comp.get("illum_mean", 128) < 45 else 0.0,
        "extreme_pose": 1.0 if pose_deg > float(s.get("flags.extreme_pose_deg", 50)) else 0.0,
    }


def fired(flags: dict[str, float]) -> dict[str, float]:
    thr = thresholds()
    return {k: v for k, v in flags.items() if v >= thr.get(k, 0.5)}


def reliability(flags: dict[str, float], comp: dict[str, float], clip_available: bool) -> tuple[str, str]:
    s = get_settings()
    low = list(s.get("flags.reliability.low_if_any") or [])
    med = list(s.get("flags.reliability.medium_if_any") or [])
    f = fired(flags)
    reasons = []
    level = "High"
    for k in low:
        if k in f:
            level = "Low"
            reasons.append(_reason(k, f[k], comp))
    if level != "Low":
        for k in med:
            if k in f:
                level = "Medium"
                reasons.append(_reason(k, f[k], comp))
    else:
        reasons += [_reason(k, f[k], comp) for k in med if k in f]
    if not clip_available and level == "High":
        level = "Medium"
        reasons.append("attribute flags unavailable (CLIP model not loaded)")
    if not reasons:
        reasons.append(f"frontal-enough, inter-eye distance {comp.get('inter_eye_px', 0):.0f} px, sharpness {comp.get('sharpness', 0):.0f}")
    return level, f"{level} — " + ", ".join(reasons)


def _reason(k: str, v: float, comp: dict[str, float]) -> str:
    if k == "too_small_for_id":
        return (f"too small for identification (inter-eye {comp.get('inter_eye_px', 0):.0f} px < "
                f"{float(get_settings().get('quality.ied_min_id_px', 12)):.0f}) — not used for matching")
    if k == "low_resolution":
        return f"inter-eye distance {comp.get('inter_eye_px', 0):.0f} px"
    if k == "extreme_pose":
        return f"pose yaw {comp.get('yaw_deg', 0):.0f}° pitch {comp.get('pitch_deg', 0):.0f}°"
    if k == "motion_blur":
        return f"blurred (sharpness {comp.get('sharpness', 0):.0f})"
    if k == "partial_face":
        return "partial face (cut by frame edge / landmarks missing)"
    if k == "face_not_visible":
        return f"face not visible — top/back of head or not a face ({v:.2f})"
    if k == "overlap_uncertain":
        return "two people's boxes overlap here — possible identity mix-up, not used as a best face"
    if k == "backlit":
        if comp.get("illum_mean", 128) < 45:
            return f"low light (mean brightness {comp.get('illum_mean', 0):.0f}/255)"
        return f"backlit (L/R asymmetry {comp.get('illum_lr_asymmetry', 0):.2f}, mean {comp.get('illum_mean', 0):.0f})"
    return f"{k.replace('_', ' ')} ({v:.2f})"


def occlusion_score(flags: dict[str, float]) -> float:
    worst = max([flags.get(k, 0.0) for k in ("mask", "helmet", "sunglasses", "face_not_visible")] + [0.6 * flags.get("partial_face", 0.0), 0.3 * flags.get("cap", 0.0)])
    return round(100.0 * (1.0 - worst), 1)
