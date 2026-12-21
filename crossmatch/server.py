"""Local web page: upload several videos, watch progress, see who appears in more than one.

No login: it listens on 127.0.0.1 only. Uploaded videos and faces stay in data/runs/ until the run is deleted.
"""
from __future__ import annotations

import json
import re
import shutil
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from crossmatch.config import get_settings

app = FastAPI(title="Same person across videos")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])  # blocks DNS rebinding
_pool = ThreadPoolExecutor(max_workers=1)  # one run at a time: the models already use the whole machine
_lock = threading.Lock()
_runs: dict[str, dict[str, Any]] = {}


def _dir(run_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", run_id):
        raise HTTPException(404, "Run not found")
    return get_settings().data_dir / "runs" / run_id


def _work(run_id: str) -> None:
    d, r = _dir(run_id), _runs[run_id]

    def on_video(i: int, state: str, frac: float, msg: str) -> None:
        with _lock:
            r["videos"][i].update(state=state, progress=round(frac, 3), message=msg)
    try:
        from crossmatch.pipeline import run

        r["state"] = "processing"
        res = run([(v["name"], d / "uploads" / str(i)) for i, v in enumerate(r["videos"])], d, on_video)
        with _lock:
            r.update(state="done", result=res)
    except Exception as e:  # noqa: BLE001
        with _lock:
            r.update(state="failed", error=f"{type(e).__name__}: {e}")
    shutil.rmtree(d / "uploads", ignore_errors=True)  # the playable copy is kept
    (d / "run.json").write_text(json.dumps(r))


@app.get("/")
def page() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.post("/api/runs")
def create(files: list[UploadFile]) -> dict[str, str]:
    s = get_settings()
    limit, most = int(s.get("server.max_upload_mb", 2048)) * 1024 * 1024, int(s.get("server.max_videos", 12))
    if not 2 <= len(files) <= most:
        raise HTTPException(422, f"Choose 2 to {most} videos.")
    run_id = uuid.uuid4().hex
    d = _dir(run_id)
    (d / "uploads").mkdir(parents=True)
    for i, f in enumerate(files):
        size = 0
        with open(d / "uploads" / str(i), "wb") as out:
            while chunk := f.file.read(4 * 1024 * 1024):
                size += len(chunk)
                if size > limit:
                    break
                out.write(chunk)
        if size > limit:
            shutil.rmtree(d)
            raise HTTPException(413, f"{f.filename} is larger than {limit // 1024 // 1024} MB.")
    _runs[run_id] = {"state": "queued", "videos": [{"name": Path(f.filename or f"video {i + 1}").name, "state": "queued", "progress": 0.0,
                                                     "message": ""} for i, f in enumerate(files)]}
    _pool.submit(_work, run_id)
    return {"id": run_id}


@app.get("/api/runs/{run_id}")
def status(run_id: str) -> dict[str, Any]:
    p = _dir(run_id) / "run.json"
    if run_id in _runs:
        with _lock:
            return json.loads(json.dumps(_runs[run_id]))
    if p.exists():
        return json.loads(p.read_text())
    raise HTTPException(404, "Run not found")


@app.delete("/api/runs/{run_id}")
def delete(run_id: str) -> dict[str, bool]:
    if status(run_id)["state"] in ("queued", "processing"):
        raise HTTPException(409, "Still processing. Delete it when it has finished.")
    shutil.rmtree(_dir(run_id), ignore_errors=True)
    _runs.pop(run_id, None)
    return {"deleted": True}


@app.get("/api/runs/{run_id}/videos/{i}")
def video(run_id: str, i: int) -> FileResponse:
    p = _dir(run_id) / "videos" / f"{i}.mp4"
    if not p.exists():
        raise HTTPException(404, "Video not found")
    return FileResponse(p, media_type="video/mp4")


@app.get("/api/runs/{run_id}/people/{i}/{track}")
def person(run_id: str, i: int, track: int) -> FileResponse:
    p = _dir(run_id) / "people" / str(i) / f"{track}.jpg"
    if not p.exists():
        raise HTTPException(404, "Person not found")
    return FileResponse(p, media_type="image/jpeg")
