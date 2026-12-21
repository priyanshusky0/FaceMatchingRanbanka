"""Which people appear in more than one video?

Every pair of people from DIFFERENT videos gets a face score and a body score (cosine mapped to 0-100 around a reference
cosine) and fused = 0.75 face + 0.25 body. A pair is linked only when it is strong and safe:
  - both sides have a usable face, face >= face_min (85) and fused >= fused_min (75), and
  - it is the MUTUAL best match between those two videos.
Links are joined into groups strongest first, and two groups merge only if every pair between them from different videos
has face >= join_face_min (80). So A~B~C never chains when A and C do not match.
Pairs without a usable face on one side are returned separately (body_only) and never grouped.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from crossmatch.config import get_settings


def to_score(cos: float, ref: float, scale: float) -> float:
    return 100.0 / (1.0 + math.exp(-(cos - ref) / scale))


def match_people(people: list[dict[str, Any]]) -> dict[str, Any]:
    """people: dicts with "video" (hashable), "face" and "body" (unit vectors or None). Indices in the result refer to it."""
    c = get_settings().get("match")
    n = len(people)
    fused, face = np.full((n, n), -1.0), np.full((n, n), np.nan)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = people[i], people[j]
            if a["video"] == b["video"]:
                continue
            f = to_score(float(a["face"] @ b["face"]), c["face_cos_ref"], c["face_cos_scale"]) if a["face"] is not None and b["face"] is not None else None
            w = to_score(float(a["body"] @ b["body"]), c["body_cos_ref"], c["body_cos_scale"]) if a["body"] is not None and b["body"] is not None else None
            if f is not None:
                face[i, j] = face[j, i] = f
            if f is not None and w is not None:
                fused[i, j] = fused[j, i] = c["face_weight"] * f + (1 - c["face_weight"]) * w
            elif f is not None or w is not None:
                fused[i, j] = fused[j, i] = f if f is not None else w

    by_video: dict[Any, list[int]] = {}
    for i, p in enumerate(people):
        by_video.setdefault(p["video"], []).append(i)
    vids = list(by_video)
    links, body_only = [], []
    for x, v1 in enumerate(vids):
        for v2 in vids[x + 1:]:
            for i in by_video[v1]:
                j = max(by_video[v2], key=lambda k: fused[i, k])
                if fused[i, j] < 0 or max(by_video[v1], key=lambda k: fused[k, j]) != i:
                    continue
                has_face = not math.isnan(face[i, j])
                rec = {"a": i, "b": j, "score": round(float(fused[i, j]), 1), "face": round(float(face[i, j]), 1) if has_face else None}
                if has_face and face[i, j] >= c["face_min"] and fused[i, j] >= c["fused_min"]:
                    links.append(rec)
                elif not has_face and fused[i, j] >= c["body_only_min"]:
                    body_only.append(rec)

    group = list(range(n))
    members = {i: {i} for i in range(n)}
    used = []
    for lk in sorted(links, key=lambda e: -e["score"]):
        ga, gb = group[lk["a"]], group[lk["b"]]
        if ga == gb:
            used.append(lk)
            continue
        if all(people[x]["video"] == people[y]["video"] or face[x, y] >= c["join_face_min"]  # NaN compares False
               for x in members[ga] for y in members[gb]):
            for m in members[gb]:
                group[m] = ga
            members[ga] |= members.pop(gb)
            used.append(lk)
    groups = []
    for g, ix in members.items():
        if len({people[i]["video"] for i in ix}) < 2:
            continue
        ls = [lk for lk in used if group[lk["a"]] == g]
        groups.append({"members": sorted(ix), "videos": len({people[i]["video"] for i in ix}),
                       "min_score": min(lk["score"] for lk in ls), "max_score": max(lk["score"] for lk in ls), "links": ls})
    groups.sort(key=lambda g: (-g["videos"], -g["max_score"]))
    return {"groups": groups, "body_only": sorted(body_only, key=lambda e: -e["score"])[:10]}
