import time

import pytest
from fastapi.testclient import TestClient

from crossmatch import pipeline, server
from crossmatch.config import get_settings


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(get_settings(), "data_dir", tmp_path)
    return TestClient(server.app)


def upload(c, n=2):
    return c.post("/api/runs", files=[("files", (f"../v{i}.mp4", b"x", "video/mp4")) for i in range(n)])


def test_run_lifecycle(client, monkeypatch, tmp_path):
    seen = []

    def fake(videos, out, on_video):
        seen.extend(p.read_bytes() for _, p in videos)
        on_video(0, "ready", 1.0, "ok")
        return {"groups": [], "body_only": [], "people": []}
    monkeypatch.setattr(pipeline, "run", fake)
    rid = upload(client).json()["id"]
    for _ in range(100):
        r = client.get(f"/api/runs/{rid}").json()
        if r["state"] == "done" and (tmp_path / "runs" / rid / "run.json").exists():
            break
        time.sleep(.02)
    assert r["state"] == "done" and seen == [b"x", b"x"] and r["videos"][0]["name"] == "v0.mp4"
    server._runs.clear()  # as after a restart
    assert client.get(f"/api/runs/{rid}").json()["state"] == "done"
    assert client.delete(f"/api/runs/{rid}").json() == {"deleted": True}
    assert client.get(f"/api/runs/{rid}").status_code == 404 and not (tmp_path / "runs" / rid).exists()


def test_rejects_bad_requests(client):
    assert upload(client, 1).status_code == 422
    assert client.get("/api/runs/..%2f..%2fetc").status_code == 404
    assert client.get("/api/runs/nothex").status_code == 404
    assert client.get("/", headers={"host": "evil.example"}).status_code == 400
    assert "Same person across videos" in client.get("/").text
