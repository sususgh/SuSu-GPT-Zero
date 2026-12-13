"""Lightweight local checkpoint registry with integrity hashes."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def register_checkpoint(checkpoint: Path, version: str, config: dict,
                        metrics: dict, metrics_path: Path) -> Path:
    registry_path = checkpoint.parent / "versions.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8")) if registry_path.exists() else {"versions": []}
    entry = {
        "version": version,
        "checkpoint": checkpoint.name,
        "sha256": sha256_file(checkpoint),
        "config": config,
        "metrics": metrics,
        "metrics_file": str(metrics_path),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    registry["versions"] = [item for item in registry["versions"] if item.get("version") != version]
    registry["versions"].append(entry)
    registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")
    return registry_path
