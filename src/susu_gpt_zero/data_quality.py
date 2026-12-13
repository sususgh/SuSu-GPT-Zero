"""Dataset ingestion staging and deterministic quality review."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

SUPPORTED_SUFFIXES = {".txt", ".md"}
EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d[\d\s().-]{7,}\d)(?!\d)")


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
    required = ("dataset_name", "source", "license", "sha256", "approved_for_training", "pii_reviewed")
    missing = [key for key in required if key not in manifest]
    if missing:
        raise ValueError(f"manifest missing required fields: {', '.join(missing)}")
    if manifest["approved_for_training"] is not True:
        raise ValueError("dataset is not explicitly approved for training")
    if manifest["pii_reviewed"] is not True:
        raise ValueError("dataset has not passed the required privacy/PII review")
    if manifest["sha256"].lower() != sha256_file(corpus_path):
        raise ValueError("dataset SHA-256 does not match the manifest")
    for key in ("dataset_name", "source", "license"):
        if not str(manifest[key]).strip():
            raise ValueError(f"manifest field {key!r} must not be empty")
    return manifest


def review_text(text: str) -> dict:
    normalized = text.strip()
    flags = []
    if len(normalized) < 40:
        flags.append("too_short")
    if EMAIL_RE.search(normalized):
        flags.append("possible_email_or_personal_data")
    if PHONE_RE.search(normalized):
        flags.append("possible_phone_or_personal_data")
    if normalized and len(set(normalized)) / len(normalized) < 0.08:
        flags.append("low_character_diversity")
    return {
        "character_count": len(normalized),
        "sha256": hashlib.sha256(normalized.encode("utf-8")).hexdigest(),
        "flags": flags,
        "review_status": "pending" if flags else "needs_human_approval",
        "approved_for_training": False,
    }


def stage_directory(source_dir: Path, output_jsonl: Path) -> dict:
    """Import local .txt/.md files into a review queue; never auto-approve."""
    if not source_dir.is_dir():
        raise NotADirectoryError(source_dir)
    seen: set[str] = set()
    records = []
    for path in sorted(source_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        digest = hashlib.sha256(text.strip().encode("utf-8")).hexdigest()
        if not text.strip() or digest in seen:
            continue
        seen.add(digest)
        records.append({
            "text": text.strip(),
            "source_path": str(path),
            "source_sha256": sha256_file(path),
            "quality": review_text(text),
            "license": "unknown",
            "approved_for_training": False,
        })
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {"records_staged": len(records), "output": str(output_jsonl), "auto_approved": 0}
