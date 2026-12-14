import json

import pytest

from susu_gpt_zero.benchmark import load_benchmark, score_predictions
from susu_gpt_zero.languages import LANGUAGES


def test_benchmark_scores_each_category_and_normalizes_punctuation():
    records = [
        {"category": "math", "prompt": "1+1?", "reference": "2。"},
        {"category": "programming", "prompt": "print", "reference": "Hello"},
        {"category": "reasoning", "prompt": "logic", "reference": "A"},
    ]
    report = score_predictions(records, ["2", "hello!", "B"])
    assert report["overall"]["samples"] == 3
    assert report["overall"]["exact_match_accuracy"] == pytest.approx(2 / 3)
    assert report["categories"]["math"]["exact_match_accuracy"] == 1.0
    assert report["categories"]["reasoning"]["exact_match_accuracy"] == 0.0


def test_benchmark_rejects_unknown_category(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps({
        "category": "general", "prompt": "question", "reference": "answer"
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="category"):
        load_benchmark(path)


def test_benchmark_requires_separate_prediction_count():
    with pytest.raises(ValueError, match="counts differ"):
        score_predictions([{"category": "math", "reference": "1"}], [])

from susu_gpt_zero.languages import LANGUAGES


def test_language_registry_covers_common_languages():
    for slug in ("python", "c", "cpp", "csharp", "java", "javascript",
                 "typescript", "go", "rust", "php", "ruby", "swift",
                 "kotlin", "sql", "bash", "html_css"):
        assert slug in LANGUAGES


def test_programming_benchmark_requires_language_and_reports_per_language(tmp_path):
    path = tmp_path / "polyglot.jsonl"
    records = [
        {"category": "programming", "language": "python", "prompt": "len", "reference": "3"},
        {"category": "programming", "language": "cpp", "prompt": "sizeof", "reference": "4"},
        {"category": "programming", "language": "rust", "prompt": "ownership", "reference": "borrow"},
    ]
    path.write_text("".join(json.dumps(x) + "\\n" for x in records), encoding="utf-8")
    loaded = load_benchmark(path)
    report = score_predictions(loaded, ["3", "4", "borrow"])
    assert report["languages"]["python"]["exact_match_accuracy"] == 1.0
    assert report["languages"]["cpp"]["samples"] == 1
    assert report["languages"]["rust"]["exact_match_accuracy"] == 1.0


def test_programming_benchmark_rejects_unknown_language(tmp_path):
    path = tmp_path / "unknown.jsonl"
    path.write_text(json.dumps({
        "category": "programming", "language": "fortran", "prompt": "x", "reference": "y"
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="language"):
        load_benchmark(path)
