import json
from pathlib import Path

from susu_gpt_zero.teacher_review import append_teacher_review, load_approved_reviews


def test_teacher_responses_are_not_auto_approved(tmp_path: Path):
    path = tmp_path / "teacher.jsonl"
    append_teacher_review(path, prompt="2+2?", teacher_name="teacher-a", teacher_response="4")
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["human_approved"] is False
    assert load_approved_reviews(path) == []
