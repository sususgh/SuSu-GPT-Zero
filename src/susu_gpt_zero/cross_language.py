"""Cross-language translation task schema and sandbox-backed equivalence checks."""
from __future__ import annotations

import json
from pathlib import Path

from .compiler_lab import run_code

SUPPORTED = {"python", "javascript", "c", "cpp", "java", "go", "rust"}


def load_task(path: Path) -> dict:
    task = json.loads(path.read_text(encoding="utf-8"))
    required = ("task_id", "specification", "source_language", "target_language",
                "source_code", "target_code", "cases")
    missing = [key for key in required if key not in task]
    if missing:
        raise ValueError(f"translation task missing fields: {', '.join(missing)}")
    if task["source_language"] not in SUPPORTED or task["target_language"] not in SUPPORTED:
        raise ValueError("unsupported source or target language")
    if task["source_language"] == task["target_language"]:
        raise ValueError("source and target languages must differ")
    if not isinstance(task["cases"], list) or not task["cases"]:
        raise ValueError("translation task requires non-empty test cases")
    return task


def evaluate_translation(task: dict, timeout_seconds: int = 8) -> dict:
    """Compare source and translated program output on identical stdin fixtures."""
    if not isinstance(task.get("cases"), list) or not task["cases"]:
        raise ValueError("translation task requires non-empty test cases")
    # stdin fixtures are deliberately not passed to arbitrary host processes.
    # This first implementation supports deterministic no-input examples only.
    if any(case.get("stdin", "") for case in task["cases"]):
        raise ValueError("stdin fixture execution is not yet supported; use no-input tasks")
    results = []
    for code_key, lang_key, label in (
        ("source_code", "source_language", "source"),
        ("target_code", "target_language", "target"),
    ):
        for index, case in enumerate(task["cases"]):
            result = run_code(task[lang_key], task[code_key], timeout_seconds=timeout_seconds)
            expected = str(case["stdout"])
            passed = result["status"] == "passed" and result["stdout"] == expected
            results.append({"side": label, "case": index, "passed": passed, "execution": result})
    source_ok = all(x["passed"] for x in results if x["side"] == "source")
    target_ok = all(x["passed"] for x in results if x["side"] == "target")
    return {"task_id": task["task_id"], "source_valid": source_ok,
            "translation_valid": target_ok, "equivalent": source_ok and target_ok,
            "results": results}
