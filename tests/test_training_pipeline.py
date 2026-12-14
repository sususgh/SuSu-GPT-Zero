import json
import subprocess
import sys
from pathlib import Path


def test_tiny_training_writes_metrics_checkpoint_and_registry(tmp_path: Path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(("人工智能推动科学研究。人工智能推动技术发展。\n" * 30), encoding="utf-8")
    validation = tmp_path / "validation.txt"
    validation.write_text(("独立验证数据用于模型评估。\n" * 20), encoding="utf-8")
    checkpoint = tmp_path / "model.pt"
    command = [
        sys.executable, "-m", "susu_gpt_zero.train",
        "--text", str(corpus), "--validation-text", str(validation), "--steps", "2", "--batch-size", "2",
        "--block-size", "8", "--width", "8", "--layers", "1",
        "--heads", "2", "--eval-interval", "1", "--eval-batches", "1",
        "--out", str(checkpoint), "--version", "test-0.0.1",
    ]
    subprocess.run(command, check=True, capture_output=True, text=True)
    assert checkpoint.is_file()
    metrics_path = checkpoint.with_suffix(".metrics.jsonl")
    rows = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    assert "validation_accuracy" in rows[-1]
    registry_path = tmp_path / "versions.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    assert registry["versions"][0]["version"] == "test-0.0.1"
    archived = tmp_path / registry["versions"][0]["checkpoint"]
    assert archived.is_file()
    import torch
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert saved["training"]["validation_corpus"] == str(validation)
    assert saved["training"]["validation_sha256"]

    resume_command = command.copy()
    resume_command[resume_command.index("--steps") + 1] = "1"
    resume_command.extend(["--resume", str(checkpoint), "--version", "test-0.0.2"])
    subprocess.run(resume_command, check=True, capture_output=True, text=True)
    updated = json.loads(registry_path.read_text(encoding="utf-8"))
    assert len(updated["versions"]) == 2
    assert (tmp_path / updated["versions"][1]["checkpoint"]).is_file()
