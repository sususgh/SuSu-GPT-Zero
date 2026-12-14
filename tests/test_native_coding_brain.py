import torch
import pytest

from susu_gpt_zero.model import TinyGPT
from susu_gpt_zero.native_coding_brain import NativeCodingBrain, NativeCodingError
from susu_gpt_zero.tokenizer import CharTokenizer


def test_native_brain_loads_its_own_checkpoint_weights(tmp_path):
    tokenizer = CharTokenizer.from_text("LANGUAGE: python\nSOURCE:\nprint('ok')\n<END>")
    model = TinyGPT(vocab_size=len(tokenizer.vocabulary), block_size=64, width=16, layers=1, heads=2)
    checkpoint = tmp_path / "native.pt"
    torch.save({
        "config": {"vocab_size": len(tokenizer.vocabulary), "block_size": 64,
                   "width": 16, "layers": 1, "heads": 2},
        "tokenizer": tokenizer.to_dict(),
        "model_state": model.state_dict(),
        "version": "test-native-1",
    }, checkpoint)

    brain = NativeCodingBrain(checkpoint)
    assert brain.model_version == "test-native-1"
    for name, value in model.state_dict().items():
        assert torch.equal(value, brain.model.state_dict()[name])


def test_native_planner_parses_model_language_and_source():
    brain = NativeCodingBrain.__new__(NativeCodingBrain)
    brain._generate = lambda prompt: "LANGUAGE: cpp\nSOURCE:\n#include <iostream>\nint main(){ std::cout << 1; }\n<END>"
    task = type("Task", (), {
        "language": None, "description": "print one", "acceptance_stdout": "1"
    })()
    language, source = brain.plan(task)
    assert language == "cpp"
    assert "std::cout" in source


def test_native_repair_uses_compiler_feedback_and_keeps_language():
    brain = NativeCodingBrain.__new__(NativeCodingBrain)
    brain.model_version = "native-test"
    prompts = []

    def generate(prompt):
        prompts.append(prompt)
        return "LANGUAGE: python\nSOURCE:\nprint('fixed')\n<END>"

    brain._generate = generate
    task = type("Task", (), {
        "language": None, "_selected_language": "python",
        "description": "print fixed", "acceptance_stdout": "fixed\n"
    })()
    repaired, diagnosis = brain.repair(
        task, "print(", {"status": "failed", "stderr": "SyntaxError", "returncode": 1}, 1
    )
    assert repaired == "print('fixed')"
    assert "SyntaxError" in prompts[0]
    assert "own checkpoint" in diagnosis


def test_native_parser_rejects_unstructured_or_wrong_language_output():
    with pytest.raises(NativeCodingError, match="format"):
        NativeCodingBrain._parse_response("I think the answer is print(1)")
    with pytest.raises(NativeCodingError, match="requires"):
        NativeCodingBrain._parse_response(
            "LANGUAGE: python\nSOURCE:\nprint(1)\n<END>", required_language="cpp"
        )
