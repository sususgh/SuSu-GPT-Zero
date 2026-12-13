"""Dataset provenance and basic safety checks for training corpora."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

REQUIRED_MANIFEST_FIELDS = (
    "dataset_name", "source", "license", "sha256",
    "approved_for_training", "pii_reviewed",
)

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def validate_corpus(path: Path, min_characters: int = 2) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"corpus file not found: {path}")
    text = path.read_text(encoding="utf-8")
    if len(text.strip()) < min_characters:
        raise ValueError("corpus is empty or too short")
    if "\x00" in text:
        raise ValueError("corpus contains NUL bytes")
    return text

def validate_manifest(corpus_path: Path, manifest_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    missing = [key for key in REQUIRED_MANIFEST_FIELDS if key not in manifest]
    if missing:
        raise ValueError(f"manifest missing required fields: {', '.join(missing)}")
    if manifest["approved_for_training"] is not True:
        raise ValueError("dataset is not explicitly approved for training")
    if manifest["pii_reviewed"] is not True:
        raise ValueError("dataset has not passed the required privacy/PII review")
    actual_hash = sha256_file(corpus_path)
    if manifest["sha256"].lower() != actual_hash:
        raise ValueError("dataset SHA-256 does not match the manifest")
    for key in ("dataset_name", "source", "license"):
        if not str(manifest[key]).strip():
            raise ValueError(f"manifest field {key!r} must not be empty")
    return manifest
