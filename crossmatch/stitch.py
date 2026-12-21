"""Within-clip tracklet stitching.

ByteTrack at the 5 fps base rate splits one person into several tracks whenever they are occluded, bend over the keypad
or leave the frame briefly (ATMA-V hand labels: 2.0 tracks per person, only half of people in one track). Fragments crowd
search results with duplicates and split a person's best faces across tracks.

This joins track B onto track A (same clip) when, and only when:
  - B starts after A ends (overlap of at most `max_overlap_s`; two people visible at once are never merged),
  - the gap is at most `max_gap_s`,
  - the OSNet appearance of A's last boxes and B's first boxes (and of the whole tracks) is above `min_cos` when B starts
    near where A ended after a short gap (`max_jump` box heights per second of gap, plus a constant), and above the
    stricter `min_cos_far` otherwise (on overhead cameras different passers-by in similar trousers look alike).
Candidates are merged greedily from the most similar; a merge is refused if it would put two time-overlapping tracks in
one group. Conservative by design: a wrong merge attaches one person's faces to another, which is worse than a split.
Every merge is recorded (tracks, cosine, gap) in the result.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np


@dataclass
class StitchParams:
    max_gap_s: float = 8.0
    max_overlap_s: float = 0.6
    min_cos: float = 0.78  # nearby re-appearance (short gap, close to where the track ended)
    min_cos_far: float = 0.86  # long gap or far from where the track ended (left and came back / another person)
    end_n: int = 4  # boxes at the end/start of a track used for the local appearance
    max_jump: float = 1.5  # box heights per second of gap
    jump_const: float = 1.0  # box heights
    jump_free_after_s: float = 3.0  # longer gaps count as 'far' whatever the position


@dataclass
class Merge:
    keep: int
    absorbed: int
    cos: float
    gap_s: float
    extra: dict[str, Any] = field(default_factory=dict)


def _l2n(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def _mean(embs: list[Optional[np.ndarray]]) -> Optional[np.ndarray]:
    e = [np.asarray(x, np.float32) for x in embs if x is not None]
    return _l2n(np.mean(e, 0)) if e else None


def plan(tracks: dict[int, list[list[float]]], embs: dict[int, list[Optional[np.ndarray]]],
         p: StitchParams = StitchParams()) -> list[Merge]:
    """tracks: tid → rows [frame, ts, x0, y0, x1, y1, conf] (sorted by time); embs: tid → per-row embedding or None
    (may be sparse). Returns merges in the order to apply (keep = surviving track id)."""
    info = {}
    for tid, rows in tracks.items():
        if not rows:
            continue
        e = embs.get(tid, [])
        idx = [i for i, x in enumerate(e) if x is not None]
        info[tid] = dict(
            t0=rows[0][1], t1=rows[-1][1], first=rows[0], last=rows[-1],
            head=_mean([e[i] for i in idx[: p.end_n]]), tail=_mean([e[i] for i in idx[-p.end_n:]]),
            all=_mean([e[i] for i in idx]),
        )
    cands = []
    for a, A in info.items():
        for b, B in info.items():
            if a == b or B["t0"] < A["t0"]:
                continue
            gap = B["t0"] - A["t1"]
            if gap < -p.max_overlap_s or gap > p.max_gap_s:
                continue
            if A["tail"] is None or B["head"] is None:
                continue
            c_local = float(A["tail"] @ B["head"])
            c_all = float(A["all"] @ B["all"])
            c = min(c_local, c_all)
            if c < p.min_cos:
                continue
            la, fb = A["last"], B["first"]
            hgt = max(1.0, 0.5 * ((la[5] - la[3]) + (fb[5] - fb[3])))
            jump = float(np.hypot((la[2] + la[4] - fb[2] - fb[4]) / 2, (la[3] + la[5] - fb[3] - fb[5]) / 2)) / hgt
            near = gap < p.jump_free_after_s and jump <= p.jump_const + p.max_jump * max(0.0, gap)
            if not near and c < p.min_cos_far:
                continue
            cands.append((c, a, b, gap, jump))
    cands.sort(key=lambda x: -x[0])
    group = {t: t for t in info}
    members: dict[int, list[int]] = {t: [t] for t in info}

    def root(t: int) -> int:
        while group[t] != t:
            t = group[t]
        return t

    def overlaps(ga: int, gb: int) -> bool:
        for x in members[ga]:
            for y in members[gb]:
                ov = min(info[x]["t1"], info[y]["t1"]) - max(info[x]["t0"], info[y]["t0"])
                if ov > p.max_overlap_s:
                    return True
        return False

    out: list[Merge] = []
    used_succ: set[int] = set()  # each track has at most one successor and one predecessor (a chain, not a tree)
    used_pred: set[int] = set()
    for c, a, b, gap, jump in cands:
        if a in used_succ or b in used_pred:
            continue
        ra, rb = root(a), root(b)
        if ra == rb or overlaps(ra, rb):
            continue
        keep, gone = (ra, rb) if info[ra]["t0"] <= info[rb]["t0"] else (rb, ra)
        group[gone] = keep
        members[keep] += members.pop(gone)
        used_succ.add(a)
        used_pred.add(b)
        out.append(Merge(keep=keep, absorbed=gone, cos=round(c, 3), gap_s=round(gap, 2), extra={"from": a, "to": b, "jump": round(jump, 2)}))
    return out


def apply(tracks: dict[int, list[list[float]]], merges: list[Merge]) -> tuple[dict[int, list[list[float]]], dict[int, int]]:
    """Returns merged tracks and old→new track id map. Rows of a time-overlapping tail (≤ max_overlap) are kept once per
    frame (the higher-confidence box)."""
    remap = {t: t for t in tracks}
    for m in merges:
        for t, r in remap.items():
            if r == m.absorbed:
                remap[t] = m.keep
    out: dict[int, dict[int, list[float]]] = {}
    for t, rows in tracks.items():
        dst = out.setdefault(remap[t], {})
        for r in rows:
            f = int(r[0])
            if f not in dst or r[6] > dst[f][6]:
                dst[f] = r
    return {t: [d[f] for f in sorted(d)] for t, d in out.items()}, remap
