import json
from pathlib import Path

import pytest

from susu_gpt_zero.data_quality import review_text, sha256_file, stage_directory, validate_manifest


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


def test_review_flags_possible_personal_data():
    result = review_text("Please contact alice@example.com for more details about this document.")
    assert "possible_email_or_personal_data" in result["flags"]
    assert result["approved_for_training"] is False


def test_staging_deduplicates_and_never_auto_approves(tmp_path: Path):
    source = tmp_path / "incoming"
    source.mkdir()
    content = "A sufficiently long sample document for the data quality staging test."
    (source / "one.txt").write_text(content, encoding="utf-8")
    (source / "two.md").write_text(content, encoding="utf-8")
    output = tmp_path / "queue.jsonl"
    result = stage_directory(source, output)
    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert result["records_staged"] == 1
    assert result["auto_approved"] == 0
    assert records[0]["approved_for_training"] is False
