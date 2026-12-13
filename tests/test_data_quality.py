import json
from pathlib import Path

import pytest

from susu_gpt_zero.data_quality import sha256_file, validate_manifest

def test_manifest_requires_explicit_approval_and_matching_hash(tmp_path: Path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("hello world", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    payload = {
        "dataset_name": "test", "source": "local test fixture", "license": "CC0",
        "sha256": sha256_file(corpus), "approved_for_training": True, "pii_reviewed": True,
    }
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    assert validate_manifest(corpus, manifest)["dataset_name"] == "test"
    payload["approved_for_training"] = False
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="not explicitly approved"):
        validate_manifest(corpus, manifest)
