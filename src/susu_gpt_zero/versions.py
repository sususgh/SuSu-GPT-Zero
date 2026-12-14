"""Immutable local checkpoint archives and a SHA-256 version registry."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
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
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", version):
        raise ValueError("version must use 1-64 letters, digits, dots, underscores or hyphens")
    archive_dir = checkpoint.parent / "versions"
    archive_dir.mkdir(parents=True, exist_ok=True)
    archived_checkpoint = archive_dir / f"{version}.pt"
    shutil.copy2(checkpoint, archived_checkpoint)

    registry_path = checkpoint.parent / "versions.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8")) if registry_path.exists() else {"versions": []}
    entry = {
        "version": version,
        "checkpoint": str(archived_checkpoint.relative_to(checkpoint.parent)),
        "sha256": sha256_file(archived_checkpoint),
        "config": config,
        "metrics": metrics,
        "metrics_file": str(metrics_path),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    registry["versions"] = [item for item in registry["versions"] if item.get("version") != version]
    registry["versions"].append(entry)
    registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")
    return registry_path
