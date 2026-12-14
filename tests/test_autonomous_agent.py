import json

from susu_gpt_zero import autonomous_agent as agent


def test_agent_stages_only_passing_code_and_never_auto_approves(tmp_path, monkeypatch):
    calls = []

    def fake_run(language, source, timeout_seconds, input_text=""):
        calls.append((language, source))
        return {
            "status": "passed",
            "stdout": "Hello SuSu\n",
            "returncode": 0,
            "sandbox": "docker-network-disabled",
        }

    monkeypatch.setattr(agent, "run_code", fake_run)
    task = agent.CodingTask(
        task_id="hello", description="print greeting",
        acceptance_stdout="Hello SuSu\n", language="python",
    )
    result = agent.run_agent(
        task,
        planner=lambda _: ("python", "print('Hello SuSu')"),
        repairer=lambda *_: (_ for _ in ()).throw(AssertionError("repair not expected")),
        candidate_queue=tmp_path / "candidates.jsonl",
        event_log=tmp_path / "events.jsonl",
    )
    assert result.status == "passed"
    assert result.attempts == 0
    candidate = json.loads((tmp_path / "candidates.jsonl").read_text(encoding="utf-8"))
    assert candidate["human_approved"] is False
    assert candidate["training_eligible"] is False
    assert candidate["approved_for_training"] is False
    events = [json.loads(x) for x in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert events[-1]["event"] == "candidate_staged_for_review"


def test_agent_bounds_repairs_and_does_not_stage_failed_code(tmp_path, monkeypatch):
    outcomes = iter([
        {"status": "failed", "stdout": "", "stderr": "SyntaxError"},
        {"status": "failed", "stdout": "", "stderr": "still failing"},
    ])
    monkeypatch.setattr(agent, "run_code", lambda *a, **k: next(outcomes))
    repairs = []

    def repairer(task, source, result, attempt):
        repairs.append(attempt)
        return source + "\n# repair attempt", "diagnosed failure"

    task = agent.CodingTask(
        task_id="broken", description="print greeting",
        acceptance_stdout="Hello\n", language="python", max_repair_attempts=1,
    )
    result = agent.run_agent(
        task,
        planner=lambda _: ("python", "print('broken')"),
        repairer=repairer,
        candidate_queue=tmp_path / "candidates.jsonl",
        failure_log=tmp_path / "failures.jsonl",
    )
    assert result.status == "needs_human_review"
    assert repairs == [1]
    assert not (tmp_path / "candidates.jsonl").exists()
    failed_record = json.loads((tmp_path / "failures.jsonl").read_text(encoding="utf-8"))
    assert failed_record["attempts"] == 1
    assert len(failed_record["attempt_history"]) == 2
    assert failed_record["training_eligible"] is False


def test_agent_rejects_planner_language_conflict(tmp_path):
    task = agent.CodingTask(
        task_id="lang", description="simple", acceptance_stdout="x\n", language="cpp"
    )
    try:
        agent.run_agent(
            task,
            planner=lambda _: ("python", "print('x')"),
            repairer=lambda *_: ("", ""),
            candidate_queue=tmp_path / "candidates.jsonl",
        )
    except ValueError as exc:
        assert "conflicts" in str(exc)
    else:
        raise AssertionError("expected language conflict to be rejected")



def test_agent_runs_every_independent_fixture_and_logs_success(tmp_path, monkeypatch):
    seen_inputs = []

    def fake_run(language, source, timeout_seconds, input_text=""):
        seen_inputs.append(input_text)
        output = {"one": "1\\n", "two": "2\\n"}[input_text]
        return {"status": "passed", "stdout": output, "stderr": "", "returncode": 0}

    monkeypatch.setattr(agent, "run_code", fake_run)
    task = agent.CodingTask(
        task_id="multi-case", description="echo input", acceptance_stdout="",
        language="python",
        test_cases=[{"stdin": "one", "stdout": "1\\n"},
                    {"stdin": "two", "stdout": "2\\n"}],
    )
    success_log = tmp_path / "successes.jsonl"
    result = agent.run_agent(
        task, planner=lambda _: ("python", "print(input())"),
        repairer=lambda *_: (_ for _ in ()).throw(AssertionError("no repair expected")),
        candidate_queue=tmp_path / "candidates.jsonl", success_log=success_log,
    )
    assert result.status == "passed"
    assert seen_inputs == ["one", "two"]
    record = json.loads(success_log.read_text(encoding="utf-8"))
    assert len(record["attempt_history"][0]["execution"]["cases"]) == 2
    assert record["training_eligible"] is False
