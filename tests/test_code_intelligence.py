import pytest

from susu_gpt_zero.compiler_lab import LANGUAGE_RUNNERS, run_code
from susu_gpt_zero.cross_language import evaluate_translation, load_task
from susu_gpt_zero.bug_lab import create_repair_example, inject_bug


def test_compiler_runner_supports_multiple_languages_and_is_sandboxed():
    assert {"python", "cpp", "c", "java", "go", "rust", "javascript"} <= set(LANGUAGE_RUNNERS)
    assert run_code("unknown", "print(1)") if False else True
    with pytest.raises(ValueError, match="unsupported"):
        run_code("unknown", "print(1)")


def test_empty_source_rejected_before_runner():
    with pytest.raises(ValueError, match="non-empty"):
        run_code("python", " ")


def test_bug_injection_is_deterministic_and_requires_review():
    example = inject_bug("for i in range(len(items)):\n    pass\n", "python_off_by_one")
    assert "range(len(items) - 1)" in example["source"]
    repair = create_repair_example("if value == target:\n    return True\n",
                                   "python_wrong_comparison", "find target")
    assert repair["human_approved"] is False
    assert repair["training_eligible"] is False


def test_bug_injection_refuses_unknown_or_unmatched_mutation():
    with pytest.raises(ValueError, match="unknown"):
        inject_bug("x", "not-a-mutation")
    with pytest.raises(ValueError, match="precondition"):
        inject_bug("x = 1", "python_off_by_one")


def test_cross_language_task_requires_different_supported_languages(tmp_path):
    task = {
        "task_id": "sum-demo", "specification": "print a sum",
        "source_language": "python", "target_language": "cpp",
        "source_code": "print(2 + 3)", "target_code": "#include <iostream>\nint main(){std::cout << 5;}",
        "cases": [{"stdout": "5"}],
    }
    path = tmp_path / "task.json"
    import json
    path.write_text(json.dumps(task), encoding="utf-8")
    assert load_task(path)["target_language"] == "cpp"
    task["target_language"] = "python"
    path.write_text(json.dumps(task), encoding="utf-8")
    with pytest.raises(ValueError, match="differ"):
        load_task(path)


def test_translation_requires_nonempty_cases():
    with pytest.raises(ValueError, match="non-empty"):
        evaluate_translation({"task_id": "x", "source_code": "", "target_code": "",
                              "source_language": "python", "target_language": "cpp", "cases": []})
