"""One video → the people in it, each with a face template and a body vector.

person detection → ByteTrack → split at identity switches → stitch fragments → drop posters → faces + quality → embeddings
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np
import supervision as sv

from crossmatch import facescore, split, stitch
from crossmatch.config import get_settings
from crossmatch.detect import get_person_detector
from crossmatch.embed import get_body_embedder, get_face_embedder, l2n
from crossmatch.faces import align_face, face_crop, frame_faces, get_face_detector, iou
from crossmatch.static_bg import static_tracks

Progress = Callable[[float, str], None]
USABLE = ("High", "Medium")


def _tracker(fps: float) -> Any:
    from trackers import ByteTrackTracker

    c = get_settings().get("tracking")
    return ByteTrackTracker(lost_track_buffer=max(1, int(round(c["lost_track_buffer_s"] * fps))), frame_rate=fps,
                            track_activation_threshold=c["track_activation_threshold"],
                            minimum_consecutive_frames=c["minimum_consecutive_frames"],
                            minimum_iou_threshold=c["minimum_iou_threshold"], high_conf_det_threshold=c["high_conf_det_threshold"])


def _crop(frame: np.ndarray, b: Any, min_w: int, min_h: int) -> Optional[np.ndarray]:
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = int(max(0, b[0])), int(max(0, b[1])), int(min(W, b[2])), int(min(H, b[3]))
    return frame[y0:y1, x0:x1] if x1 - x0 >= min_w and y1 - y0 >= min_h else None


def _overlap_of_smaller(a: Any, b: Any) -> float:
    i = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    m = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return i / m if m > 0 else 0.0


def _spread(rows: list[list[float]], n: int = 6) -> list[list[float]]:
    """Up to n boxes spread over the track, preferring confident, large ones."""
    if len(rows) <= n:
        return rows
    size = lambda r: r[6] * (r[4] - r[2]) * (r[5] - r[3])  # noqa: E731
    return [max((rows[i] for i in c), key=size) for c in np.array_split(np.arange(len(rows)), n)]


def face_template(faces: list[dict[str, Any]], k: int = 5) -> Optional[np.ndarray]:
    """Quality-weighted mean of the k best usable faces."""
    fs = sorted((f for f in faces if f["reliability"] in USABLE), key=lambda f: -f["quality"])[:k]
    if not fs:
        return None
    return l2n(np.average(np.stack([f["embedding"] for f in fs]), axis=0, weights=[max(1e-3, f["quality"] / 100) for f in fs]))


def analyse_video(path: Path, thumbs: Path, progress: Optional[Progress] = None) -> list[dict[str, Any]]:
    """path: normalised MP4. Returns one dict per person; writes one thumbnail per person into `thumbs`."""
    s = get_settings()
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {path.name}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    step = max(1, int(round(fps / float(s.get("detection.base_fps", 5.0)))))
    max_side, every = int(s.get("detection.max_side", 1280)), int(s.get("tracking.embed_every", 5))
    upper, min_face = float(s.get("faces.upper_body_fraction", 0.55)), float(s.get("faces.min_face_px", 12))
    det, fdet, femb, bemb, tracker = get_person_detector(), get_face_detector(), get_face_embedder(), get_body_embedder(), _tracker(fps / step)

    tracks: dict[int, list[list[float]]] = {}          # id → [frame, second, x0, y0, x1, y1, confidence]
    look: dict[int, dict[int, np.ndarray]] = {}        # id → frame → body embedding (for split/stitch)
    faces: list[dict[str, Any]] = []
    pending: list[tuple[dict[str, Any], dict[str, Any]]] = []
    fi = n = 0
    while True:
        if fi % step:
            if not cap.grab():
                break
            fi += 1
            continue
        ok, frame = cap.read()
        if not ok:
            break
        sc = min(1.0, max_side / max(frame.shape[:2]))
        small = cv2.resize(frame, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA) if sc < 1 else frame
        boxes = det.detect(small)
        if sc < 1 and len(boxes):
            boxes[:, :4] /= sc
        tr = tracker.update(sv.Detections(xyxy=boxes[:, :4], confidence=boxes[:, 4], class_id=np.zeros(len(boxes), int))
                            if len(boxes) else sv.Detections.empty())
        cur: list[tuple[int, np.ndarray]] = []
        if len(tr) and tr.tracker_id is not None:
            conf = tr.confidence if tr.confidence is not None else np.ones(len(tr))
            for b, c, tid in zip(tr.xyxy, conf, tr.tracker_id):
                if tid is not None and int(tid) >= 0:
                    cur.append((int(tid), b))
                    tracks.setdefault(int(tid), []).append([fi, fi / fps, *map(float, b), float(c)])
        if cur and n % every == 0:
            crops = [(t, _crop(frame, b, 8, 16)) for t, b in cur]
            crops = [(t, c) for t, c in crops if c is not None]
            for (t, _), e in zip(crops, bemb.embed_many([c for _, c in crops])):
                look.setdefault(t, {})[fi] = e
        for f, owner in frame_faces(frame, small, sc, cur, fdet, upper, True, min_face, upper):
            if owner is None:
                continue
            crop, _ = face_crop(frame, f.bbox)
            if crop.size == 0:
                continue
            try:
                aligned = align_face(frame, f)
            except cv2.error:
                continue
            rec = {"track": owner, "frame": fi, "second": fi / fps, "crop": crop, "embedding": femb.embed(aligned)}
            faces.append(rec)
            pending.append((rec, facescore.prepare(frame, f, aligned, crop)))
            if len(pending) >= 32:
                facescore.finalize(pending)
                pending = []
        fi += 1
        n += 1
        if progress and n % 5 == 0:
            progress(0.95 * min(1.0, fi / total), f"{len(tracks)} person tracks, {len(faces)} faces")
    cap.release()
    facescore.finalize(pending)
    if n == 0:
        raise RuntimeError("No frames could be decoded")

    # one track per person: cut at identity switches, then join fragments
    tracks = {t: r for t, r in tracks.items() if len(r) >= 2}
    tracks, look, cuts = split.split_tracks(tracks, look, split.SplitParams(**s.get("tracking.split")))
    merges = stitch.plan(tracks, {t: [look.get(t, {}).get(int(r[0])) for r in rows] for t, rows in tracks.items()},
                         stitch.StitchParams(**s.get("tracking.stitch")))
    tracks, remap = stitch.apply(tracks, merges)
    for f in faces:
        t = split.piece_of(cuts, f["track"], f["frame"])
        f["track"] = remap.get(t, t)

    # posters and printed photos
    long = {t: r for t, r in tracks.items() if r[-1][1] - r[0][1] >= float(s.get("tracking.static_min_duration_s", 10))}
    static = set(static_tracks(str(path), long, threshold=float(s.get("tracking.static_pixel_change", 0.03))))
    median = lambda r: np.median(np.array([x[2:6] for x in r]), 0)  # noqa: E731
    places = [median(tracks[t]) for t in static]
    static |= {t for t, r in tracks.items() if any(iou(median(r), m) >= 0.7 for m in places)}
    tracks = {t: r for t, r in tracks.items() if t not in static}

    # while two people's boxes overlap heavily, a face may belong to either: do not use it
    by_frame: dict[int, list[tuple[int, list[float]]]] = {}
    for t, rows in tracks.items():
        for r in rows:
            by_frame.setdefault(int(r[0]), []).append((t, r[2:6]))
    thr = float(s.get("tracking.overlap_uncertain", 0.6))
    unsure = {(t, k) for k, items in by_frame.items() for i, (t, a) in enumerate(items)
              for j, (_, b) in enumerate(items) if i != j and _overlap_of_smaller(a, b) >= thr}
    for f in faces:
        if (f["track"], f["frame"]) in unsure:
            f["reliability"], f["reason"] = "Low", "two people's boxes overlap here"

    # body vector: mean over up to 6 crops spread over the track
    want: dict[int, list[tuple[int, list[float]]]] = {}
    for t, rows in tracks.items():
        for r in _spread(rows):
            want.setdefault(int(r[0]), []).append((t, r))
    bodies: dict[int, list[tuple[float, np.ndarray, np.ndarray]]] = {}
    cap = cv2.VideoCapture(str(path))
    for k in sorted(want):
        cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        ok, frame = cap.read()
        if not ok:
            continue
        cs = [(t, r, _crop(frame, r[2:6], 16, 32)) for t, r in want[k]]
        cs = [(t, r, c) for t, r, c in cs if c is not None]
        for (t, r, c), e in zip(cs, bemb.embed_many([c for _, _, c in cs])):
            bodies.setdefault(t, []).append((r[1], c.copy(), e))
    cap.release()

    thumbs.mkdir(parents=True, exist_ok=True)
    people = []
    for t, rows in sorted(tracks.items()):
        good = sorted((f for f in faces if f["track"] == t and f["reliability"] in USABLE), key=lambda f: -f["quality"])
        body = bodies.get(t, [])
        if not good and not body:
            continue
        img, at = (good[0]["crop"], good[0]["second"]) if good else (body[len(body) // 2][1], body[len(body) // 2][0])
        k = 240 / max(img.shape[:2])
        cv2.imwrite(str(thumbs / f"{t}.jpg"), cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA))
        people.append({"track": t, "first_s": round(rows[0][1], 1), "last_s": round(rows[-1][1], 1), "seek_s": round(at, 2),
                       "usable_faces": len(good), "face": face_template(good, int(s.get("match.top_faces", 5))),
                       "body": l2n(np.mean([e for _, _, e in body], 0)) if body else None})
    if progress:
        progress(1.0, f"{len(people)} people")
    return people
