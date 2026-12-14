import json

import pytest

from susu_gpt_zero.benchmark import load_benchmark, score_predictions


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
