"""Identity-switch splitting: cut where a track's appearance changes person, never inside a consistent track."""
from __future__ import annotations

import numpy as np

from crossmatch.split import SplitParams, find_cuts, piece_of, split_tracks


def _person(seed: int, n: int, noise: float = 0.15) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    base = rng.normal(size=64)
    out = []
    for _ in range(n):
        v = base + noise * np.linalg.norm(base) / 8 * rng.normal(size=64)
        out.append(v / np.linalg.norm(v))
    return out


def _track(embs: list[np.ndarray], f0: int = 0, step: int = 25) -> tuple[list[list[float]], dict[int, np.ndarray]]:
    rows, app = [], {}
    for i, e in enumerate(embs):
        f = f0 + i * step
        for j in range(5):  # 5 box rows per appearance sample (5 fps vs 1 Hz embeddings)
            rows.append([f + j * 5, (f + j * 5) / 25, 10.0, 10.0, 60.0, 160.0, 0.9])
        app[f] = e
    return rows, app


def test_switch_is_cut_near_the_change():
    rows, app = _track(_person(1, 8) + _person(2, 8))
    out, out_app, cuts = split_tracks({7: rows}, {7: app}, SplitParams())
    assert len(cuts) == 1 and len(out) == 2
    assert abs(cuts[0]["at_frame"] - 8 * 25) <= 25
    assert piece_of(cuts, 7, 10) == 7 and piece_of(cuts, 7, 15 * 25) == cuts[0]["new_track"]


def test_consistent_track_not_cut():
    rows, app = _track(_person(3, 20))
    out, _, cuts = split_tracks({1: rows}, {1: app}, SplitParams())
    assert cuts == [] and list(out) == [1]


def test_two_switches_found():
    E = np.asarray(_person(1, 6) + _person(2, 6) + _person(1, 6), np.float32)
    ks = [k for k, _, _ in find_cuts(E, SplitParams())]
    assert len(ks) == 2 and abs(ks[0] - 5) <= 1 and abs(ks[1] - 11) <= 1


def test_too_few_samples_left_alone():
    rows, app = _track(_person(1, 2) + _person(2, 1))
    _, _, cuts = split_tracks({1: rows}, {1: app}, SplitParams())
    assert cuts == []
