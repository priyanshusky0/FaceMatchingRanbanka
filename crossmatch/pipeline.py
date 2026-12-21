"""Several video files → groups of people seen in more than one of them. Used by the web page and the command line."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from crossmatch.analyse import analyse_video
from crossmatch.ingest import normalize
from crossmatch.match import match_people


def run(videos: list[tuple[str, Path]], out: Path, on_video: Callable[[int, str, float, str], None]) -> dict[str, Any]:
    """videos: (display name, path). on_video(index, state, fraction, message); state: processing | ready | failed."""
    people: list[dict[str, Any]] = []
    for i, (name, src) in enumerate(videos):
        try:
            on_video(i, "processing", 0.0, "Preparing video")
            dst = out / "videos" / f"{i}.mp4"
            r = normalize(src, dst, name)
            if r.status != "ready":
                on_video(i, "failed", 1.0, r.message)
                continue
            found = analyse_video(dst, out / "people" / str(i), lambda f, m, i=i: on_video(i, "processing", f, m))
            people += [{**p, "video": i} for p in found]
            on_video(i, "ready", 1.0, f"{len(found)} people, {sum(p['face'] is not None for p in found)} with a usable face")
        except Exception as e:  # noqa: BLE001  (one bad video must not stop the others)
            on_video(i, "failed", 1.0, f"{type(e).__name__}: {e}")
    res = match_people(people)
    res["people"] = [{"video": p["video"], "video_name": videos[p["video"]][0], "has_face": p["face"] is not None,
                      **{k: p[k] for k in ("track", "first_s", "last_s", "seek_s", "usable_faces")}} for p in people]
    return res
