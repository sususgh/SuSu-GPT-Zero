import json
from pathlib import Path

from susu_gpt_zero.curriculum import build_curriculum


def test_curriculum_prioritizes_weak_categories_without_auto_ingestion(tmp_path: Path):
    evaluation = tmp_path / "eval.json"
    evaluation.write_text(json.dumps({
        "categories": [
            {"name": "coding", "accuracy": 0.8, "samples": 20},
            {"name": "math", "accuracy": 0.3, "samples": 20},
            {"name": "science", "accuracy": 0.2, "samples": 2},
        ]
    }), encoding="utf-8")
    output = tmp_path / "curriculum.json"
    plan = build_curriculum(evaluation, output, min_samples=5)
    assert plan["focus_areas"][0]["category"] == "math"
    assert plan["requires_human_dataset_approval"] is True
    assert plan["auto_ingested_training_data"] is False
