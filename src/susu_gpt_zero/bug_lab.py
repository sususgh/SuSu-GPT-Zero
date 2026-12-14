"""Deterministic, explainable bug mutations for code-repair curriculum generation."""
from __future__ import annotations

import hashlib


MUTATIONS = {
    "python_off_by_one": {
        "language": "python",
        "before": "for i in range(len(items)):",
        "after": "for i in range(len(items) - 1):",
        "bug": "off_by_one",
    },
    "python_wrong_comparison": {
        "language": "python",
        "before": "if value == target:",
        "after": "if value != target:",
        "bug": "wrong_comparison",
    },
    "cpp_off_by_one": {
        "language": "cpp",
        "before": "i < n",
        "after": "i <= n",
        "bug": "off_by_one",
    },
    "javascript_strict_equality": {
        "language": "javascript",
        "before": "value === target",
        "after": "value !== target",
        "bug": "wrong_comparison",
    },
}


def inject_bug(source: str, mutation_id: str) -> dict:
    if mutation_id not in MUTATIONS:
        raise ValueError(f"unknown mutation: {mutation_id}")
    mutation = MUTATIONS[mutation_id]
    if mutation["before"] not in source:
        raise ValueError("mutation precondition not found; source left unchanged")
    mutated = source.replace(mutation["before"], mutation["after"], 1)
    if mutated == source:
        raise ValueError("mutation did not change source")
    return {
        "language": mutation["language"], "bug_type": mutation["bug"],
        "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "buggy_sha256": hashlib.sha256(mutated.encode()).hexdigest(),
        "source": mutated, "mutation_id": mutation_id,
        "requires_human_review": True,
    }


def create_repair_example(source: str, mutation_id: str, task: str) -> dict:
    mutation = inject_bug(source, mutation_id)
    return {
        "category": "programming", "language": mutation["language"],
        "prompt": f"Find and repair the {mutation['bug_type']} bug in this code. Task: {task}\n\n{mutation['source']}",
        "response": source,
        "metadata": {key: value for key, value in mutation.items() if key != "source"},
        "human_approved": False, "training_eligible": False,
    }
