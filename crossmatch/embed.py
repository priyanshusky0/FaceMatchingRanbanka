"""Face (AdaFace IR-18) and body (OSNet-AIN) embeddings. All vectors are L2-normalised, so inner product = cosine."""
from __future__ import annotations

import threading
from functools import lru_cache

import cv2
import numpy as np

from crossmatch.config import get_settings


def l2n(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


class FaceEmbedder:
    """AdaFace (Kim et al., CVPR 2022). Input: 5-point-aligned 112x112 BGR crop, (x - 127.5) / 127.5. Output 512-d."""

    def __init__(self) -> None:
        import onnxruntime as ort

        p = get_settings().models_dir / "adaface_ir_18.onnx"
        if not p.exists():
            raise FileNotFoundError(f"{p} missing — run scripts/download_models.py")
        so = ort.SessionOptions()
        so.log_severity_level = 3
        have = ort.get_available_providers()
        provs = [x for x in ("CUDAExecutionProvider", "CoreMLExecutionProvider") if x in have] + ["CPUExecutionProvider"]
        self.sess = ort.InferenceSession(str(p), so, providers=provs)
        self.inp = self.sess.get_inputs()[0].name
        self._lock = threading.Lock()

    def embed(self, aligned_bgr: np.ndarray) -> np.ndarray:
        x = (cv2.resize(aligned_bgr, (112, 112)).astype(np.float32) - 127.5) / 127.5
        with self._lock:
            return l2n(self.sess.run(None, {self.inp: np.ascontiguousarray(x.transpose(2, 0, 1)[None])})[0][0])


class BodyEmbedder:
    MEAN = np.array([0.485, 0.456, 0.406], np.float32)
    STD = np.array([0.229, 0.224, 0.225], np.float32)

    def __init__(self) -> None:
        import torch

        from crossmatch.osnet_ain import load_osnet_ain

        p = get_settings().models_dir / "osnet_ain_x1_0_msmt17.pth"
        if not p.exists():
            raise FileNotFoundError(f"{p} missing — run scripts/download_models.py")
        self.torch = torch
        self.model = load_osnet_ain(str(p))
        self._lock = threading.Lock()

    def embed_many(self, crops_bgr: list[np.ndarray]) -> np.ndarray:
        if not crops_bgr:
            return np.zeros((0, 512), np.float32)
        x = np.stack([(cv2.resize(c, (128, 256))[:, :, ::-1].astype(np.float32) / 255.0 - self.MEAN) / self.STD for c in crops_bgr])
        with self._lock, self.torch.no_grad():
            return l2n(self.model(self.torch.from_numpy(x.transpose(0, 3, 1, 2).copy())).numpy())


@lru_cache
def get_face_embedder() -> FaceEmbedder:
    return FaceEmbedder()


@lru_cache
def get_body_embedder() -> BodyEmbedder:
    return BodyEmbedder()
