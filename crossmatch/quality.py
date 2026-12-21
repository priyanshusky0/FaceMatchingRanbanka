"""Interpretable face-quality components (0–100 each). Pure numpy/OpenCV.

Components
- sharpness:    variance of the Laplacian on the 112×112 aligned crop (fixed size ⇒ normalised by face size),
                saturating curve 100·(1 − exp(−var / ref)).
- pose:         yaw from the asymmetry of eye→nose distances, pitch from the nose position between the eye line
                and the mouth line (geometric approximation from 5 landmarks); 100·exp(−(angle / falloff)²).
- illumination: brightness near mid-grey, enough contrast, few clipped pixels, little left/right asymmetry
                (backlight from the kiosk door makes one side dark).
- resolution:   inter-eye distance (IED) in original pixels: 0→30 below `ied_low`, 30→100 up to `ied_good`.
- detector:     detector confidence ×100.
(occlusion is added by the flags stage.)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

import cv2
import numpy as np


@dataclass
class QualityParams:
    sharpness_ref: float = 120.0
    ied_low_px: float = 20.0
    ied_good_px: float = 60.0
    pose_falloff_deg: float = 45.0


def sharpness_score(aligned_bgr: Optional[np.ndarray], ref: float) -> tuple[float, float]:
    if aligned_bgr is None or aligned_bgr.size == 0:
        return 0.0, 0.0
    g = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY) if aligned_bgr.ndim == 3 else aligned_bgr
    g = cv2.resize(g, (112, 112), interpolation=cv2.INTER_AREA)
    # central region only (hair/background edges would inflate sharpness)
    g = g[16:100, 20:92]
    var = float(cv2.Laplacian(g, cv2.CV_64F).var())
    return 100.0 * (1.0 - math.exp(-var / max(1e-6, ref))), var


def pose_angles(lm: np.ndarray) -> tuple[float, float, float]:
    """(yaw, pitch, roll) in degrees from YuNet landmarks: [r_eye, l_eye, nose, r_mouth, l_mouth] (image coords)."""
    re, le, nose, rm, lmo = (np.asarray(p, dtype=np.float64) for p in lm[:5])
    eye_vec = le - re
    roll = math.degrees(math.atan2(eye_vec[1], eye_vec[0]))
    # rotate into the eye-line frame so roll does not leak into yaw/pitch
    c, s = math.cos(-math.radians(roll)), math.sin(-math.radians(roll))
    R = np.array([[c, -s], [s, c]])
    re2, le2, n2, rm2, lm2 = (R @ (p - re) for p in (re, le, nose, rm, lmo))
    d_r = abs(n2[0] - re2[0])
    d_l = abs(le2[0] - n2[0])
    asym = (d_r - d_l) / max(1e-6, d_r + d_l)  # −1 … 1
    yaw = math.degrees(math.asin(max(-1.0, min(1.0, 1.25 * asym))))
    eye_y = (re2[1] + le2[1]) / 2
    mouth_y = (rm2[1] + lm2[1]) / 2
    span = mouth_y - eye_y
    if span <= 1e-6:
        return yaw, 90.0, roll  # mouth above eyes: implausible/extreme
    r = (n2[1] - eye_y) / span  # ~0.55 frontal; smaller = looking up, larger = looking down
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2.2 * (r - 0.55)))))
    return yaw, pitch, roll


def pose_score(lm: np.ndarray, falloff: float) -> tuple[float, float, float, float]:
    yaw, pitch, roll = pose_angles(lm)
    ang = math.hypot(yaw, pitch)
    return 100.0 * math.exp(-((ang / max(1e-6, falloff)) ** 2)), yaw, pitch, roll


def illumination_score(face_bgr: np.ndarray) -> tuple[float, dict[str, float]]:
    if face_bgr is None or face_bgr.size == 0:
        return 0.0, {}
    g = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    mean, std = float(g.mean()), float(g.std())
    clipped = float(((g < 8) | (g > 247)).mean())
    h, w = g.shape
    left, right = g[:, : w // 2].mean(), g[:, w - w // 2:].mean()
    asym = float(abs(left - right) / max(1.0, (left + right) / 2))
    s_mean = math.exp(-(((mean - 128.0) / 70.0) ** 2))
    s_con = min(1.0, std / 40.0)
    s_clip = max(0.0, 1.0 - 4.0 * clipped)
    s_asym = max(0.0, 1.0 - asym / 0.6)
    score = 100.0 * (0.35 * s_mean + 0.25 * s_con + 0.2 * s_clip + 0.2 * s_asym)
    return score, {"mean": round(mean, 1), "contrast": round(std, 1), "clipped": round(clipped, 3), "lr_asymmetry": round(asym, 3)}


def resolution_score(ied: float, low: float, good: float) -> float:
    if ied <= 0:
        return 0.0
    if ied < low:
        return 30.0 * ied / low
    if ied < good:
        return 30.0 + 70.0 * (ied - low) / (good - low)
    return 100.0


def compute_components(face_crop_bgr: np.ndarray, aligned_bgr: Optional[np.ndarray], landmarks: np.ndarray,
                       det_score: float, p: QualityParams) -> dict[str, Any]:
    lm = np.asarray(landmarks, dtype=np.float64).reshape(5, 2)
    ied = float(np.linalg.norm(lm[0] - lm[1]))
    sh, lap_var = sharpness_score(aligned_bgr, p.sharpness_ref)
    po, yaw, pitch, roll = pose_score(lm, p.pose_falloff_deg)
    il, il_d = illumination_score(face_crop_bgr)
    return {
        "sharpness": round(sh, 1), "pose": round(po, 1), "illumination": round(il, 1),
        "resolution": round(resolution_score(ied, p.ied_low_px, p.ied_good_px), 1), "detector": round(100.0 * det_score, 1),
        "inter_eye_px": round(ied, 1), "laplacian_var": round(lap_var, 1), "yaw_deg": round(yaw, 1),
        "pitch_deg": round(pitch, 1), "roll_deg": round(roll, 1), **{f"illum_{k}": v for k, v in il_d.items()},
    }


def weighted_total(components: dict[str, float], weights: dict[str, float]) -> float:
    num = sum(weights[k] * components[k] for k in weights if k in components)
    den = sum(weights[k] for k in weights if k in components)
    return round(num / den, 1) if den else 0.0
