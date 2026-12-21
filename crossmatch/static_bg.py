"""Static background "people": posters, standees and printed photos on walls that the person detector
rightly sees as people. A real person — even one standing still at the keypad — changes the pixels inside their box
(head, hands, breathing, clothing); a printed photo does not. For each track we compare up to 12 crops taken at the
track's MEDIAN box over its lifetime: median mean-absolute grey difference between consecutive crops < 0.05 → static.

Measured: wall poster 0.004–0.029 vs people 0.11–0.15 (incl. a person standing still for 2 min at the ATM).
Static tracks are dropped from the analysis (with their faces).
"""
from __future__ import annotations

from typing import Any, Sequence

import cv2
import numpy as np

THRESHOLD = 0.05


def pixel_change(cap: Any, rows: Sequence[Sequence[float]], n: int = 12) -> float:
    rows = sorted(rows, key=lambda r: r[1])
    mb = np.median(np.array([r[2:6] for r in rows], np.float64), 0)
    x0, y0, x1, y1 = [int(round(v)) for v in mb]
    x0, y0 = max(0, x0), max(0, y0)
    crops = []
    for i in np.linspace(0, len(rows) - 1, min(n, len(rows))).astype(int):
        cap.set(cv2.CAP_PROP_POS_MSEC, float(rows[i][1]) * 1000.0)
        ok, fr = cap.read()
        if not ok or fr is None:
            continue
        c = fr[y0:y1, x0:x1]
        if c.size:
            crops.append(cv2.resize(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), (32, 64)).astype(np.float32))
    d = [float(np.mean(np.abs(a - b))) / 255.0 for a, b in zip(crops, crops[1:])]
    return float(np.median(d)) if d else 1.0


def static_tracks(video_path: str, track_rows: dict[int, list], min_samples: int = 3, threshold: float = THRESHOLD) -> dict[int, float]:
    """{track_id: pixel_change} for tracks judged static (never a real person)."""
    cap = cv2.VideoCapture(video_path)
    out = {}
    try:
        for tid, rows in track_rows.items():
            if len(rows) < min_samples:
                continue
            ch = pixel_change(cap, rows)
            if ch < threshold:
                out[tid] = round(ch, 4)
    finally:
        cap.release()
    return out
