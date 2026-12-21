"""Split tracks at identity switches (the "split" half of split-then-connect, cf. GTA-Link / tracklet refinement).

When two people cross, grapple or stand close, ByteTrack (IoU-only association) can hand one person's track over to the
other. On hand-labelled ATMA-V ~13 % of tracks contained two people. That is worse than fragmentation: the track's best
faces then belong to two people, so matching can return the wrong person's face.

Change-point test on the track's appearance samples (OSNet embeddings, ~1 per second):
  for each cut k, before = mean of the w samples up to k, after = mean of the w samples from k+1;
  cross = cos(before, after); within = mean cosine of those samples to their own side's mean;
  split at the k with the largest (within − cross) if cross < max_cross and within − cross ≥ min_drop,
  each side having ≥ min_side samples. Repeat on each piece (binary segmentation).
The cut is placed halfway between the two samples. Pieces that are really the same person are joined back by stitching,
so a spurious cut costs little; a missed switch costs a wrong face.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class SplitParams:
    enabled: bool = True
    window: int = 4  # samples each side
    min_side: int = 2  # samples each side of a cut
    max_cross: float = 0.60
    min_drop: float = 0.30


def _l2n(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def find_cuts(E: np.ndarray, p: SplitParams, lo: int = 0, hi: Optional[int] = None) -> list[tuple[int, float, float]]:
    """E: (n, d) L2-normalised samples in time order. Returns [(k, cross, drop)] meaning cut between k and k+1."""
    hi = len(E) if hi is None else hi
    if hi - lo < 2 * p.min_side:
        return []
    best = None
    for k in range(lo + p.min_side - 1, hi - p.min_side):
        A = E[max(lo, k - p.window + 1): k + 1]
        B = E[k + 1: min(hi, k + 1 + p.window)]
        ma, mb = _l2n(A.mean(0)), _l2n(B.mean(0))
        cross = float(ma @ mb)
        within = float(np.concatenate([A @ ma, B @ mb]).mean())
        drop = within - cross
        if cross < p.max_cross and drop >= p.min_drop and (best is None or drop > best[2]):
            best = (k, cross, drop)
    if best is None:
        return []
    k = best[0]
    return find_cuts(E, p, lo, k + 1) + [best] + find_cuts(E, p, k + 1, hi)


def split_tracks(tracks: dict[int, list[list[float]]], app: dict[int, dict[int, np.ndarray]],
                 p: SplitParams = SplitParams()) -> tuple[dict[int, list[list[float]]], dict[int, dict[int, np.ndarray]], list[dict]]:
    """tracks: tid → rows [frame, ts, ...]; app: tid → {frame: embedding}. Returns new tracks, new app, cut records
    (each with "bounds"/"ids" so other per-frame data can be re-assigned with `piece_of`). New pieces get fresh ids above
    the current maximum; the first piece keeps the original id."""
    if not p.enabled:
        return tracks, app, []
    next_id = max(tracks, default=0) + 1
    out_t: dict[int, list[list[float]]] = {}
    out_a: dict[int, dict[int, np.ndarray]] = {}
    cuts_all: list[dict] = []
    for tid, rows in tracks.items():
        a = app.get(tid, {})
        frames = sorted(f for f in a if a[f] is not None)
        if len(frames) < 2 * p.min_side:
            out_t[tid], out_a[tid] = rows, a
            continue
        E = _l2n(np.asarray([a[f] for f in frames], np.float32))
        cuts = find_cuts(E, p)
        if not cuts:
            out_t[tid], out_a[tid] = rows, a
            continue
        bounds = [(frames[k] + frames[k + 1]) / 2 for k, _, _ in cuts]  # cut frame positions
        ids = [tid] + list(range(next_id, next_id + len(bounds)))
        next_id += len(bounds)
        for r in rows:
            seg = int(np.searchsorted(bounds, r[0]))
            out_t.setdefault(ids[seg], []).append(r)
        for f, e in a.items():
            seg = int(np.searchsorted(bounds, f))
            out_a.setdefault(ids[seg], {})[f] = e
        for (k, cross, drop), b, new in zip(cuts, bounds, ids[1:]):
            cuts_all.append({"track": tid, "new_track": new, "at_frame": int(b), "cross": round(cross, 3), "drop": round(drop, 3),
                             "bounds": bounds, "ids": ids})
    out_t = {t: r for t, r in out_t.items() if len(r) >= 2}
    return out_t, out_a, cuts_all


def piece_of(cuts: list[dict], tid: int, frame: float) -> int:
    """Track id after splitting for something (e.g. a face) that belonged to `tid` at `frame`."""
    for c in cuts:
        if c["track"] == tid:
            return int(c["ids"][int(np.searchsorted(c["bounds"], frame))])
    return tid
