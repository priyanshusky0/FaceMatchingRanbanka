"""Face detection (YuNet, 5 landmarks), alignment, and assignment of faces to person tracks."""
from __future__ import annotations

import threading
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Optional, Protocol

import cv2
import numpy as np

from crossmatch.config import get_settings

YUNET_FILE = "face_detection_yunet_2023mar.onnx"
SFACE_FILE = "face_recognition_sface_2021dec.onnx"


@dataclass
class Face:
    bbox: np.ndarray  # x0, y0, x1, y1 (frame pixels)
    landmarks: np.ndarray  # (5, 2): right eye, left eye, nose tip, right mouth corner, left mouth corner
    score: float
    raw: np.ndarray  # YuNet 15-vector in frame coordinates (needed by SFace.alignCrop)


class FaceDetector(Protocol):
    name: str

    def detect(self, img_bgr: np.ndarray) -> list[Face]: ...


class YuNetDetector:
    name = "YuNet 2023mar (OpenCV Zoo)"

    def __init__(self, score: float = 0.6, nms: float = 0.3):
        path = get_settings().models_dir / YUNET_FILE
        if not path.exists():
            raise FileNotFoundError(f"{path} missing — run scripts/download_models.py")
        self.det = cv2.FaceDetectorYN.create(str(path), "", (320, 320), score, nms, 5000)
        self._lock = threading.Lock()

    def detect(self, img_bgr: np.ndarray, offset: tuple[float, float] = (0.0, 0.0), upscale_small: bool = True) -> list[Face]:
        h, w = img_bgr.shape[:2]
        if h < 8 or w < 8:
            return []
        scale = 1.0
        img = img_bgr
        # YuNet's smallest anchor is ~10 px; upscale tiny crops so distant faces are still found
        if upscale_small and max(h, w) < 320:
            scale = 320.0 / max(h, w)
            img = cv2.resize(img_bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_LINEAR)
        with self._lock:
            self.det.setInputSize((img.shape[1], img.shape[0]))
            _, out = self.det.detect(img)
        faces: list[Face] = []
        if out is None:
            return faces
        ox, oy = offset
        for r in out:
            r = r.astype(np.float64).copy()
            r[:14] /= scale
            r[0] += ox  # x, y of the box (r[2], r[3] are width/height: no offset)
            r[1] += oy
            r[4:14:2] += ox  # landmarks
            r[5:14:2] += oy
            x, y, bw, bh = r[:4]
            faces.append(Face(np.array([x, y, x + bw, y + bh]), r[4:14].reshape(5, 2), float(r[14]), r.astype(np.float32)))
        return faces


@lru_cache
def get_face_detector() -> YuNetDetector:
    s = get_settings()
    return YuNetDetector(float(s.get("faces.score_threshold", 0.6)), float(s.get("faces.nms_threshold", 0.3)))


@lru_cache
def get_aligner() -> "cv2.FaceRecognizerSF":
    path = get_settings().models_dir / SFACE_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} missing — run scripts/download_models.py")
    return cv2.FaceRecognizerSF.create(str(path), "")


def align_face(frame_bgr: np.ndarray, face: Face) -> np.ndarray:
    """112x112 aligned crop using SFace's similarity transform on the 5 landmarks."""
    return get_aligner().alignCrop(frame_bgr, face.raw)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


def dedupe(faces: list[Face], thr: float = 0.4) -> list[Face]:
    out: list[Face] = []
    for f in sorted(faces, key=lambda f: -f.score):
        if all(iou(f.bbox, g.bbox) < thr for g in out):
            out.append(f)
    return out


def assign_to_tracks(faces: list[Face], tracks: list[tuple[int, np.ndarray]], upper_frac: float = 0.55) -> list[Optional[int]]:
    """Assign each face to the person box that contains its centre in the box's upper part.

    Ties go to the box whose upper region is smallest (closest fit). Returns tracker ids or None.
    """
    out: list[Optional[int]] = []
    for f in faces:
        cx, cy = (f.bbox[0] + f.bbox[2]) / 2, (f.bbox[1] + f.bbox[3]) / 2
        best, best_area = None, float("inf")
        for tid, b in tracks:
            bw, bh = b[2] - b[0], b[3] - b[1]
            top = b[1] - 0.1 * bh
            if b[0] - 0.05 * bw <= cx <= b[2] + 0.05 * bw and top <= cy <= b[1] + upper_frac * bh:
                area = bw * bh
                if area < best_area:
                    best, best_area = tid, area
        out.append(best)
    return out


def face_crop(frame: np.ndarray, bbox: np.ndarray, margin: float = 0.35) -> tuple[np.ndarray, list[int]]:
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = bbox
    bw, bh = x1 - x0, y1 - y0
    cx0 = int(max(0, x0 - margin * bw))
    cy0 = int(max(0, y0 - margin * bh))
    cx1 = int(min(w, x1 + margin * bw))
    cy1 = int(min(h, y1 + margin * bh))
    return frame[cy0:cy1, cx0:cx1].copy(), [cx0, cy0, cx1, cy1]


def frame_faces(frame: np.ndarray, small: np.ndarray, sc: float, cur: list[tuple[int, np.ndarray]], fdet: Any,
                search_upper: float = 0.55, full_pass: bool = True, min_face: float = 12.0, assign_upper: float = 0.55,
                full_fdet: Any = None) -> list[tuple[Face, Optional[int]]]:
    """All faces of one sampled frame with their owning track. `fdet` runs on the head-and-shoulders crop of every
    tracked person (full resolution); `full_fdet` (default: fdet) runs on the whole downscaled frame. Upper-body crops of tracked people (full resolution)
    + an optional full-frame pass on the downscaled frame, deduplicated, then assigned to the person whose box has the
    face centre in its top `assign_upper` part."""
    cand: list[Face] = []
    for _, b in cur:
        bw, bh = b[2] - b[0], b[3] - b[1]
        x0 = int(max(0, b[0] - 0.1 * bw)); x1 = int(min(frame.shape[1], b[2] + 0.1 * bw))
        y0 = int(max(0, b[1] - 0.1 * bh)); y1 = int(min(frame.shape[0], b[1] + search_upper * bh))
        if x1 - x0 >= 8 and y1 - y0 >= 8:
            cand += fdet.detect(frame[y0:y1, x0:x1], offset=(x0, y0))
    if full_pass:
        fs = (full_fdet or fdet).detect(small, upscale_small=False)
        for f in fs:
            if sc < 1:
                f.bbox /= sc; f.landmarks /= sc; f.raw[:14] /= sc
        cand += fs
    cand = [f for f in dedupe(cand) if (f.bbox[2] - f.bbox[0]) >= min_face]
    return list(zip(cand, assign_to_tracks(cand, cur, assign_upper)))
