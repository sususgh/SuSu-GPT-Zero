import json

import pytest

from susu_gpt_zero.self_improvement import (
    analyze_errors, build_review_queue, compare_and_promote, write_active_version,
)


def test_analyze_errors_ranks_weakest_category_first():
    report = {"metadata": {"predictions": [
        {"category": "math", "prediction": "3", "reference": "4", "prompt": "2+2"},
        {"category": "math", "prediction": "5", "reference": "4", "prompt": "2+2"},
        {"category": "chinese", "prediction": "你好", "reference": "你好", "prompt": "问候"},
    ]}}
    ranked = analyze_errors(report)
    assert ranked[0]["category"] == "math"
    assert ranked[0]["error_rate"] == 1.0


def test_teacher_candidates_never_auto_approved_and_deduplicated(tmp_path):
    record = {"category": "math", "prompt": "Explain a simple algebra equation clearly",
              "response": "An equation states two expressions are equal."}
    report = build_review_queue([record, record], tmp_path / "queue.jsonl")
    items = [json.loads(x) for x in (tmp_path / "queue.jsonl").read_text().splitlines()]
    assert report["auto_approved"] == 0
    assert items[0]["human_approved"] is False
    assert items[1]["review_status"] == "rejected"
    assert "duplicate_candidate" in items[1]["quality_issues"]


def test_promotion_requires_gain_and_no_regression():
    baseline = {"overall": {"exact_match_accuracy": 0.5},
                "categories": {"math": {"exact_match_accuracy": 0.5},
                               "programming": {"exact_match_accuracy": 0.5}}}
    better = {"overall": {"exact_match_accuracy": 0.6},
              "categories": {"math": {"exact_match_accuracy": 0.6},
                             "programming": {"exact_match_accuracy": 0.5}}}
    assert compare_and_promote(baseline, better)["promoted"] is True
    worse = {"overall": {"exact_match_accuracy": 0.7},
             "categories": {"math": {"exact_match_accuracy": 0.8},
                            "programming": {"exact_match_accuracy": 0.2}}}
    assert compare_and_promote(baseline, worse)["promoted"] is False


def test_failed_promotion_never_writes_active_pointer(tmp_path):
    with pytest.raises(ValueError, match="promotion gate failed"):
        write_active_version(tmp_path / "active.json", tmp_path / "candidate.pt", {"promoted": False})
