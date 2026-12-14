"""Held-out, read-only benchmark runner for SuSu GPT checkpoints."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import unicodedata

import torch

from .languages import LANGUAGES

from .model import TinyGPT
from .tokenizer import tokenizer_from_dict
from .versions import sha256_file

ALLOWED_CATEGORIES = {"math", "programming", "chinese", "reasoning"}


def load_benchmark(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    records = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
        if not isinstance(item, dict):
            raise ValueError(f"{path}:{line_no}: expected a JSON object")
        category, prompt, reference = item.get("category"), item.get("prompt"), item.get("reference")
        if category not in ALLOWED_CATEGORIES:
            raise ValueError(f"{path}:{line_no}: category must be one of {sorted(ALLOWED_CATEGORIES)}")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{path}:{line_no}: prompt must be non-empty")
        if not isinstance(reference, str) or not reference.strip():
            raise ValueError(f"{path}:{line_no}: reference must be non-empty")
        language = item.get("language")
        if category == "programming":
            if language not in LANGUAGES:
                raise ValueError(f"{path}:{line_no}: programming records require a supported 'language' slug")
        elif language is not None:
            raise ValueError(f"{path}:{line_no}: language is only valid for programming records")
        records.append({"category": category, "prompt": prompt.strip(), "reference": reference.strip(),
                        **({"language": language} if language else {})})
    if not records:
        raise ValueError("benchmark contains no records")
    return records


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(char for char in text if not char.isspace() and not unicodedata.category(char).startswith("P"))


def score_predictions(records: list[dict[str, str]], predictions: list[str]) -> dict:
    if len(records) != len(predictions):
        raise ValueError("record and prediction counts differ")
    groups: dict[str, list[dict]] = defaultdict(list)
    language_groups: dict[str, list[dict]] = defaultdict(list)
    for record, prediction in zip(records, predictions):
        expected = normalize(record["reference"])
        actual = normalize(prediction)
        exact = bool(expected) and actual == expected
        expected_chars, actual_chars = list(expected), list(actual)
        overlap = sum(min(expected_chars.count(char), actual_chars.count(char)) for char in set(expected_chars))
        precision = overlap / len(actual_chars) if actual_chars else 0.0
        recall = overlap / len(expected_chars) if expected_chars else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        score = {"exact_match": int(exact), "char_f1": f1}
        groups[record["category"]].append(score)
        if record.get("language"):
            language_groups[record["language"]].append(score)
    def summarize(items):
        return {
            "samples": len(items),
            "exact_match_accuracy": sum(x["exact_match"] for x in items) / len(items),
            "mean_char_f1": sum(x["char_f1"] for x in items) / len(items),
        }
    all_scores = [score for items in groups.values() for score in items]
    return {
        "overall": summarize(all_scores),
        "categories": {name: summarize(groups[name]) for name in sorted(groups)},
        "languages": {name: summarize(language_groups[name]) for name in sorted(language_groups)},
        "metric_note": "Exact match is strict after Unicode normalization, whitespace removal and punctuation removal. Character F1 is a diagnostic overlap metric, not semantic correctness.",
    }


def run_benchmark(checkpoint_path: Path, dataset_path: Path, max_new_tokens: int = 96,
                  temperature: float = 0.0) -> dict:
    if max_new_tokens < 1 or temperature < 0:
        raise ValueError("max_new_tokens must be positive and temperature must be non-negative")
    records = load_benchmark(dataset_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    tokenizer = tokenizer_from_dict(checkpoint["tokenizer"])
    model = TinyGPT(**checkpoint["config"])
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    predictions = []
    for record in records:
        prompt_ids = tokenizer.encode(record["prompt"])
        if not prompt_ids:
            raise ValueError("benchmark prompt encoded to no tokens")
        input_ids = torch.tensor([prompt_ids], dtype=torch.long)
        generated = model.generate(input_ids, max_new_tokens=max_new_tokens,
                                   temperature=max(temperature, 1e-5))[0].tolist()
        completion = tokenizer.decode(generated[len(prompt_ids):])
        predictions.append(completion.strip())
    report = score_predictions(records, predictions)
    report["metadata"] = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "dataset": str(dataset_path),
        "dataset_sha256": sha256_file(dataset_path),
        "samples": len(records),
        "model_version": checkpoint.get("version", "unknown"),
        "weights_origin": "SuSu GPT checkpoint; expected to originate from random initialization",
        "predictions": [{"category": r["category"], "prompt": r["prompt"],
                         "reference": r["reference"], "prediction": p}
                        for r, p in zip(records, predictions)],
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("reports/benchmark.json"))
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()
    report = run_benchmark(args.checkpoint, args.dataset, args.max_new_tokens, args.temperature)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"overall": report["overall"], "categories": report["categories"],
                      "report": str(args.out)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
