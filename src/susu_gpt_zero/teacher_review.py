"""Teacher-assisted data review queue; teacher output is never auto-approved."""
from __future__ import annotations

import json
from pathlib import Path


def append_teacher_review(path: Path, *, prompt: str, teacher_name: str,
                          teacher_response: str, critique: str = "") -> None:
    if not prompt.strip() or not teacher_name.strip() or not teacher_response.strip():
        raise ValueError("prompt, teacher_name and teacher_response are required")
    record = {
        "prompt": prompt,
        "teacher": teacher_name,
        "response": teacher_response,
        "critique": critique,
        "human_approved": False,
        "training_eligible": False,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_approved_reviews(path: Path) -> list[dict]:
    approved = []
    if not path.exists():
        return approved
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("human_approved") is True and record.get("training_eligible") is True:
            approved.append(record)
    return approved
