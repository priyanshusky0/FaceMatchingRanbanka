#!/usr/bin/env python3
"""Fetch every model into models/ and verify its SHA-256 (one-time; everything runs offline afterwards).

    python scripts/download_models.py            # about 1.1 GB
    python scripts/download_models.py --verify   # only check what is present
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"

# name, url, sha256, licence, required
REGISTRY: list[dict] = [
    {"file": "rf-detr-nano.pth", "url": "https://repo.roboflow.com/rfdetr/nano_coco/checkpoint_best_regular.pth",
     "sha256": "d8d6b9ee57d4d0ed2b1f305163624712a0532cb7bce0c747317984fc5457440d", "licence": "Apache-2.0", "required": True,
     "purpose": "person detection"},
    {"file": "face_detection_yunet_2023mar.onnx",
     "url": "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
     "sha256": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4", "licence": "MIT", "required": True,
     "purpose": "face detection + 5 landmarks"},
    {"file": "face_recognition_sface_2021dec.onnx",
     "url": "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
     "sha256": "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79", "licence": "Apache-2.0", "required": True,
     "purpose": "face alignment"},
    {"file": "open_clip_vit_b32_laion2b.safetensors",
     "url": "https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K/resolve/main/open_clip_model.safetensors",
     "sha256": "ac4f8c4b88af6d963118cbf40ad93176d092abbedfcb752601ae1866352656e6", "licence": "MIT", "required": True,
     "purpose": "zero-shot reliability flags (mask/helmet/cap/sunglasses)"},
    {"file": "osnet_ain_x1_0_msmt17.pth",
     "url": "https://huggingface.co/kaiyangzhou/osnet/resolve/main/osnet_ain_x1_0_msmt17_256x128_amsgrad_ep50_lr0.0015_coslr_b64_fb10_softmax_labsmth_flip_jitter.pth",
     "sha256": "8a07e8da38946f7cee37f4561617bf8b6d2fe8f3a4027852893ea092e46d919f", "licence": "MIT", "required": True,
     "purpose": "body re-identification (512-d), fallback when faces are masked"},
    # AdaFace (mk-minchul/AdaFace) via the UniFace mirror
    {"file": "adaface_ir_18.onnx", "url": "https://huggingface.co/yakhyo/uniface-weights/resolve/main/adaface_ir_18.onnx", 
     "sha256": "6b6a35772fb636cdd4fa86520c1a259d0c41472a76f70f802b351837a00d9870", "licence": "MIT code; weights trained on WebFace4M, non-commercial research", "required": True,
     "purpose": "face embeddings (AdaFace IR-18, 512-d)"},
]


def all_entries() -> list[dict]:
    return list(REGISTRY)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dst: Path) -> None:
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "model-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as out:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while chunk := r.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            if total:
                sys.stdout.write(f"\r  {dst.name}: {done / total:6.1%} of {total / 1e6:.1f} MB")
                sys.stdout.flush()
    sys.stdout.write("\n")
    shutil.move(tmp, dst)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true", help="verify only, no download")
    a = ap.parse_args()
    MODELS.mkdir(exist_ok=True)
    bad = 0
    manifest = {}
    for e in all_entries():
        p = MODELS / e["file"]
        if not p.exists():
            if a.verify:
                print(f"MISSING  {e['file']}")
                bad += e.get("required", False)
                continue
            print(f"download {e['file']} ({e['licence']}) …")
            try:
                fetch(e["url"], p)
            except Exception as ex:  # noqa: BLE001
                print(f"FAILED   {e['file']}: {ex}")
                bad += 1
                continue
        digest = sha256(p)
        if e.get("sha256") and digest != e["sha256"]:
            print(f"CHECKSUM MISMATCH {e['file']}: got {digest}, expected {e['sha256']} — file moved aside")
            p.rename(p.with_suffix(p.suffix + ".bad"))
            bad += 1
            continue
        status = "ok" if e.get("sha256") else "ok (unpinned; pin this sha256)"
        print(f"{status:8s} {e['file']}  sha256={digest}")
        manifest[e["file"]] = {"sha256": digest, "licence": e["licence"], "url": e["url"], "purpose": e.get("purpose", "")}
    (MODELS / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
