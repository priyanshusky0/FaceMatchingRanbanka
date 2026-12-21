"""Settings: config.yaml at the project root (or the file named by CROSSMATCH_CONFIG)."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]


class Settings:
    """Thin wrapper over the YAML tree: settings.get("match.face_min")."""

    def __init__(self, raw: dict[str, Any]):
        self.raw = raw
        self.root = ROOT
        self.data_dir = Path(os.environ.get("CROSSMATCH_DATA", ROOT / "data")).resolve()
        self.models_dir = Path(os.environ.get("CROSSMATCH_MODELS", ROOT / "models")).resolve()

    def get(self, dotted: str, default: Any = None) -> Any:
        cur: Any = self.raw
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur


@lru_cache
def get_settings() -> Settings:
    path = Path(os.environ.get("CROSSMATCH_CONFIG", ROOT / "config.yaml"))
    return Settings(yaml.safe_load(path.read_text()) or {})
