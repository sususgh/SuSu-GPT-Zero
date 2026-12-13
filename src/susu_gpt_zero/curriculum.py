"""Evidence-led curriculum planner for controlled self-improvement."""
from __future__ import annotations

import json
from pathlib import Path


def build_curriculum(evaluation_path: Path, output_path: Path,
                     min_samples: int = 5, max_focus_areas: int = 3) -> dict:
    """Prioritize weak benchmark categories without inventing training answers.

    Input JSON shape:
      {"categories":[{"name":"math","accuracy":0.42,"samples":20}, ...]}
    Output is a review plan. It never writes to the training corpus.
    """
    if min_samples < 1 or max_focus_areas < 1:
        raise ValueError("min_samples and max_focus_areas must be positive")
    payload = json.loads(evaluation_path.read_text(encoding="utf-8"))
    categories = payload.get("categories")
    if not isinstance(categories, list):
        raise ValueError("evaluation file must contain a categories list")
    eligible = []
    for item in categories:
        name = str(item.get("name", "")).strip()
        accuracy = item.get("accuracy")
        samples = item.get("samples")
        if not name or not isinstance(accuracy, (int, float)) or not isinstance(samples, int):
            continue
        if not 0 <= accuracy <= 1 or samples < min_samples:
            continue
        eligible.append({"category": name, "accuracy": float(accuracy), "samples": samples})
    eligible.sort(key=lambda item: (item["accuracy"], -item["samples"], item["category"]))
    plan = {
        "source_evaluation": str(evaluation_path),
        "focus_areas": eligible[:max_focus_areas],
        "requires_human_dataset_approval": True,
        "auto_ingested_training_data": False,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    return plan
