from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load(path: Path | None = None) -> dict:
    return yaml.safe_load((path or ROOT / "config" / "settings.yaml").read_text())
