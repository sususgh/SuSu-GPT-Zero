"""Guarded autonomous coding-agent orchestration for the SuSu GPT research model.

The agent loop is provider/model agnostic: a planner and repair callback may be
wired to SuSu GPT, a local model, or a teacher API. Generated code is executed
only through the Docker sandbox in compiler_lab; candidate training records are
staged for human review and are never auto-approved.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .compiler_lab import LANGUAGE_RUNNERS, run_code


@dataclass
class CodingTask:
    task_id: str
    description: str
    acceptance_stdout: str
    language: str | None = None
    max_repair_attempts: int = 2
    timeout_seconds: int = 8
    test_cases: list[dict] | None = None

    def validate(self) -> None:
        if not self.task_id.strip() or not self.description.strip():
            raise ValueError("task_id and description are required")
        if self.language is not None and self.language not in LANGUAGE_RUNNERS:
            raise ValueError(f"unsupported language: {self.language}")
        if not 0 <= self.max_repair_attempts <= 5:
            raise ValueError("max_repair_attempts must be between 0 and 5")
        if not 1 <= self.timeout_seconds <= 30:
            raise ValueError("timeout_seconds must be between 1 and 30")
        if self.test_cases is not None:
            if not self.test_cases:
                raise ValueError("test_cases must contain at least one independent fixture")
            for index, case in enumerate(self.test_cases):
                if not isinstance(case, dict) or not isinstance(case.get("stdin", ""), str) or not isinstance(case.get("stdout"), str):
                    raise ValueError(f"test_cases[{index}] requires string stdin and stdout fields")


@dataclass
class AgentResult:
    task_id: str
    language: str
    status: str
    attempts: int
    source: str
    execution: dict
    diagnosis: str
    candidate_path: str | None = None


Planner = Callable[[CodingTask], tuple[str, str]]
Repairer = Callable[[CodingTask, str, dict, int], tuple[str, str]]


def _append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_agent(
    task: CodingTask,
    *,
    planner: Planner,
    repairer: Repairer,
    candidate_queue: Path,
    event_log: Path | None = None,
    success_log: Path | None = None,
    failure_log: Path | None = None,
) -> AgentResult:
    """Plan -> sandbox -> diagnose/repair loop -> unapproved SFT candidate."""
    task.validate()

    def event(name: str, **fields) -> None:
        if event_log:
            _append_jsonl(event_log, {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "event": name, "task_id": task.task_id, **fields,
            })

    language, source = planner(task)
    if language not in LANGUAGE_RUNNERS:
        raise ValueError(f"planner selected unsupported language: {language}")
    if task.language and language != task.language:
        raise ValueError("planner language conflicts with the task's required language")
    # Keep the model's language decision available to its repair callback.
    task._selected_language = language
    if not isinstance(source, str) or not source.strip():
        raise ValueError("planner returned empty source code")

    attempts = 0
    initial_source = source
    attempt_history = []
    event("task_planned", language=language, source_sha256=hashlib.sha256(source.encode()).hexdigest())
    while True:
        fixtures = task.test_cases or [{"stdin": "", "stdout": task.acceptance_stdout}]
        case_results = [
            run_code(language, source, timeout_seconds=task.timeout_seconds,
                     input_text=fixture.get("stdin", ""))
            for fixture in fixtures
        ]
        case_checks = [
            result.get("status") == "passed" and result.get("stdout", "") == fixture["stdout"]
            for fixture, result in zip(fixtures, case_results)
        ]
        passed = all(case_checks)
        execution = {
            "status": "passed" if passed else "failed",
            "returncode": 0 if passed else next(
                (result.get("returncode") for result, ok in zip(case_results, case_checks) if not ok), 1
            ),
            "stdout": "\\n".join(result.get("stdout", "") for result in case_results),
            "stderr": "\\n".join(result.get("stderr", "") for result in case_results),
            "sandbox": "docker-network-disabled",
            "cases": [
                {"index": index, "passed": ok, "expected_stdout": fixtures[index]["stdout"],
                 "execution": result}
                for index, (result, ok) in enumerate(zip(case_results, case_checks))
            ],
        }
        attempt_history.append({"attempt": attempts, "source": source, "execution": execution, "passed": passed})
        event("sandbox_result", attempt=attempts, status=execution.get("status"),
              returncode=execution.get("returncode"), acceptance_passed=passed)
        if passed:
            status = "passed"
            diagnosis = "Sandbox execution succeeded and stdout matched the acceptance fixture."
            break
        if attempts >= task.max_repair_attempts:
            status = "needs_human_review"
            diagnosis = "Acceptance test did not pass within the repair budget."
            break
        attempts += 1
        event("repair_started", attempt=attempts)
        source, diagnosis = repairer(task, source, execution, attempts)
        if not isinstance(source, str) or not source.strip():
            raise ValueError("repairer returned empty source")
        event("repair_generated", attempt=attempts,
              source_sha256=hashlib.sha256(source.encode()).hexdigest(),
              diagnosis=diagnosis)

    candidate_path = None
    if status == "passed":
        record = {
            "category": "programming",
            "language": language,
            "prompt": (
                f"Task: {task.description}\n"
                f"Acceptance output: {task.acceptance_stdout!r}\n"
                "Write a correct program satisfying the task."
            ),
            "response": source,
            "metadata": {
                "task_id": task.task_id,
                "agent": "susu-gpt-autonomous-coding-agent",
                "attempts": attempts,
                "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
                "sandbox": execution.get("sandbox"),
                "reviewed_at": None,
            },
            "human_approved": False,
            "training_eligible": False,
            "approved_for_training": False,
        }
        _append_jsonl(candidate_queue, record)
        candidate_path = str(candidate_queue)
        event("candidate_staged_for_review", candidate_path=candidate_path)
    else:
        event("task_requires_human_review", attempts=attempts, diagnosis=diagnosis)

    analysis_record = {
        "task": asdict(task),
        "language": language,
        "status": status,
        "initial_source": initial_source,
        "final_source": source,
        "attempts": attempts,
        "attempt_history": attempt_history,
        "diagnosis": diagnosis,
        "human_approved": False,
        "training_eligible": False,
    }
    destination = success_log if status == "passed" else failure_log
    if destination:
        _append_jsonl(destination, analysis_record)

    return AgentResult(
        task_id=task.task_id, language=language, status=status,
        attempts=attempts, source=source, execution=execution,
        diagnosis=diagnosis, candidate_path=candidate_path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, required=True,
                        help="JSON task with task_id, description, acceptance_stdout, language")
    parser.add_argument("--source", type=Path,
                        help="Initial source file for sandbox-only smoke-test mode")
    parser.add_argument("--checkpoint", type=Path,
                        help="Use this SuSu GPT checkpoint for native planning and repair")
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--candidate-queue", type=Path, default=Path("data/review/coding_candidates.jsonl"))
    parser.add_argument("--events", type=Path, default=Path("runs/coding-agent/events.jsonl"))
    parser.add_argument("--success-log", type=Path, default=Path("runs/coding-agent/successes.jsonl"))
    parser.add_argument("--failure-log", type=Path, default=Path("runs/coding-agent/failures.jsonl"))
    args = parser.parse_args()
    task_data = json.loads(args.task.read_text(encoding="utf-8"))
    task = CodingTask(**task_data)

    if args.checkpoint:
        if args.source:
            parser.error("--checkpoint and --source are mutually exclusive")
        from .native_coding_brain import NativeCodingBrain
        brain = NativeCodingBrain(args.checkpoint, max_new_tokens=args.max_new_tokens)
        planner, repairer = brain.plan, brain.repair
        print(f"Native SuSu GPT checkpoint loaded: {brain.checkpoint} (version={brain.model_version})")
    else:
        if not args.source:
            parser.error("provide --checkpoint for native mode or --source for smoke-test mode")
        if not task.language:
            parser.error("smoke-test mode requires an explicit task language")
        source = args.source.read_text(encoding="utf-8")

        def planner(_task: CodingTask) -> tuple[str, str]:
            return _task.language, source

        def no_repair(_task: CodingTask, current: str, execution: dict, attempt: int):
            return current, f"No model repair adapter configured (attempt {attempt}); last result={execution.get('status')}."

        repairer = no_repair

    result = run_agent(task, planner=planner, repairer=repairer,
                       candidate_queue=args.candidate_queue, event_log=args.events,
                       success_log=args.success_log, failure_log=args.failure_log)
    print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
    raise SystemExit(0 if result.status == "passed" else 1)


if __name__ == "__main__":
    main()
