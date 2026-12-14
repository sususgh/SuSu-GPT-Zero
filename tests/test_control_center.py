import json

from susu_gpt_zero.control import emit_event, wait_if_paused, write_control
from susu_gpt_zero.self_improvement import compare_and_promote


def test_control_file_stop_and_pause_resume(tmp_path):
    control = tmp_path / "control.json"
    events = tmp_path / "events.jsonl"
    write_control(control, "stop")
    assert wait_if_paused(control, events) is False
    write_control(control, "run")
    assert wait_if_paused(control, events) is True
    rows = [json.loads(line) for line in events.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["event"] == "training_stop_requested"


def test_event_stream_is_append_only_jsonl(tmp_path):
    path = tmp_path / "events.jsonl"
    emit_event(path, "teacher_request_started", model="teacher-a")
    emit_event(path, "teacher_request_succeeded", candidates=3)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [row["event"] for row in rows] == ["teacher_request_started", "teacher_request_succeeded"]


def test_language_regression_is_visible_and_blocks_promotion():
    baseline = {
        "overall": {"exact_match_accuracy": 0.5},
        "categories": {"programming": {"exact_match_accuracy": 0.5}},
        "languages": {"python": {"exact_match_accuracy": 0.8}, "cpp": {"exact_match_accuracy": 0.4}},
    }
    candidate = {
        "overall": {"exact_match_accuracy": 0.7},
        "categories": {"programming": {"exact_match_accuracy": 0.7}},
        "languages": {"python": {"exact_match_accuracy": 0.9}, "cpp": {"exact_match_accuracy": 0.2}},
    }
    result = compare_and_promote(baseline, candidate)
    assert result["language_changes"]["python"]["absolute_gain"] > 0
    assert "cpp" in result["language_regressions"]
    assert result["promoted"] is False
