"""Tracklet stitching: joins fragments of one person, never merges people seen at the same time or far-apart look-alikes."""
from __future__ import annotations

import numpy as np

from crossmatch.stitch import StitchParams, apply, plan


def _rows(t0: float, t1: float, x: float, fps: float = 5.0) -> list[list[float]]:
    n = int(round((t1 - t0) * fps)) + 1
    return [[int(round((t0 + i / fps) * 25)), t0 + i / fps, x, 100.0, x + 50, 300.0, 0.9] for i in range(n)]


def _emb(seed: int, noise: float = 0.0, k: int = 0) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=64)
    if noise:
        v = v + noise * np.random.default_rng(1000 + k).normal(size=64)
    return v / np.linalg.norm(v)


def _embs(rows: list, seed: int) -> list:
    return [_emb(seed, 0.1, i) for i in range(len(rows))]


def test_joins_fragment_after_short_gap_nearby():
    a, b = _rows(0, 4, 100), _rows(5, 9, 110)
    m = plan({1: a, 2: b}, {1: _embs(a, 7), 2: _embs(b, 7)})
    assert len(m) == 1 and m[0].keep == 1 and m[0].absorbed == 2
    merged, remap = apply({1: a, 2: b}, m)
    assert list(merged) == [1] and remap[2] == 1 and len(merged[1]) == len(a) + len(b)


def test_never_merges_people_visible_together():
    a, b = _rows(0, 6, 100), _rows(2, 8, 400)  # overlap 4 s
    assert plan({1: a, 2: b}, {1: _embs(a, 7), 2: _embs(b, 7)}) == []


def test_different_appearance_not_merged():
    a, b = _rows(0, 4, 100), _rows(5, 9, 110)
    assert plan({1: a, 2: b}, {1: _embs(a, 7), 2: _embs(b, 8)}) == []


def test_far_reappearance_needs_stricter_similarity():
    a, b = _rows(0, 4, 100), _rows(9, 12, 900)  # 5 s gap, far away
    # cosine ~0.82 to A: enough for a nearby re-appearance, not for a far one
    base = _emb(7)
    other = _emb(9)
    mix = 0.82 * base + np.sqrt(1 - 0.82 ** 2) * (other - (other @ base) * base) / np.linalg.norm(other - (other @ base) * base)
    eb = [mix for _ in b]
    p = StitchParams(max_gap_s=8)
    assert plan({1: a, 2: b}, {1: [base for _ in a], 2: eb}, p) == []
    near = _rows(4.6, 8, 110)
    assert len(plan({1: a, 3: near}, {1: [base for _ in a], 3: [mix for _ in near]}, p)) == 1


def test_chain_of_three_and_no_branching():
    a, b, c = _rows(0, 3, 100), _rows(4, 6, 105), _rows(7, 9, 110)
    d = _rows(4, 6, 600)  # same look, same time as b → b and d can't both join a
    e = {1: _embs(a, 7), 2: _embs(b, 7), 3: _embs(c, 7), 4: _embs(d, 7)}
    m = plan({1: a, 2: b, 3: c, 4: d}, e)
    merged, remap = apply({1: a, 2: b, 3: c, 4: d}, m)
    assert remap[2] == remap[3] == 1
    assert remap[4] != 1
