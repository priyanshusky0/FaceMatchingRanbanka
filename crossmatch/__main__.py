"""python -m crossmatch serve            → web page on http://127.0.0.1:8100
python -m crossmatch match a.mp4 b.mp4  → prints the groups, writes result.json, thumbnails and playable copies"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(prog="crossmatch", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sv = sub.add_parser("serve", help="start the web page")
    sv.add_argument("--port", type=int, default=8100)
    m = sub.add_parser("match", help="match people across video files")
    m.add_argument("videos", nargs="+", type=Path)
    m.add_argument("--out", type=Path, default=Path("crossmatch_out"))
    a = ap.parse_args()
    if a.cmd == "serve":
        import uvicorn

        uvicorn.run("crossmatch.server:app", host="127.0.0.1", port=a.port)
        return 0
    missing = [str(v) for v in a.videos if not v.is_file()]
    if missing or len(a.videos) < 2:
        print(f"Not found: {', '.join(missing)}" if missing else "Give at least 2 videos.", file=sys.stderr)
        return 2
    from crossmatch.pipeline import run

    last: dict[int, str] = {}

    def show(i: int, state: str, frac: float, msg: str) -> None:
        if last.get(i) != state:
            last[i] = state
            print(f"[{i + 1}/{len(a.videos)}] {a.videos[i].name}: {state} {msg}", file=sys.stderr, flush=True)

    r = run([(v.name, v) for v in a.videos], a.out, show)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "result.json").write_text(json.dumps(r, indent=2))
    print(f"\n{len(r['groups'])} group(s) of people seen in more than one video (candidates: check them by eye)")
    for k, g in enumerate(r["groups"], 1):
        print(f"\nGroup {k}: {g['videos']} videos, score {g['min_score']}-{g['max_score']}")
        for i in g["members"]:
            p = r["people"][i]
            print(f"  {p['video_name']}  {p['first_s']}-{p['last_s']} s  best view {p['seek_s']} s  (person {p['track']})")
    print(f"\nDetails: {a.out / 'result.json'}")
    return 1 if "failed" in last.values() else 0


if __name__ == "__main__":
    raise SystemExit(main())
