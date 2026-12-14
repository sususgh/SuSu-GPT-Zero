import json
from pathlib import Path

import torch

from susu_gpt_zero.model import TinyGPT
from susu_gpt_zero.sft import encode_sft_record, load_jsonl
from susu_gpt_zero.tokenizer import ChineseTokenizer


def test_sft_masks_instruction_and_trains_response_only():
    tokenizer = ChineseTokenizer.from_text("### Instruction:\\n问候\\n### Response:\\n你好世界")
    inputs, labels = encode_sft_record(
        {"prompt": "问候", "response": "你好世界"}, tokenizer, block_size=64
    )
    assert len(inputs) == len(labels)
    assert -100 in labels
    assert any(value != -100 for value in labels)


def test_load_jsonl_rejects_missing_response(tmp_path: Path):
    data = tmp_path / "bad.jsonl"
    data.write_text(json.dumps({"prompt": "hello"}), encoding="utf-8")
    try:
        load_jsonl(data)
    except ValueError as exc:
        assert "response" in str(exc)
    else:
        raise AssertionError("invalid SFT record was accepted")


def test_sft_cli_creates_auditable_checkpoint(tmp_path: Path):
    tokenizer = ChineseTokenizer.from_text(
        "### Instruction:\\n问题答案验证训练中文文本数据编程数学\\n### Response:\\n"
    )
    config = {"vocab_size": len(tokenizer.vocabulary), "block_size": 32,
              "width": 8, "layers": 1, "heads": 2}
    base = tmp_path / "base.pt"
    torch.save({
        "model_state": TinyGPT(**config).state_dict(),
        "optimizer_state": {},
        "config": config,
        "tokenizer": tokenizer.to_dict(),
        "step": 0,
    }, base)

    train = tmp_path / "train.jsonl"
    validation = tmp_path / "validation.jsonl"
    train.write_text(
        "".join(json.dumps({"prompt": f"问题{i}", "response": f"答案{i}"}, ensure_ascii=False) + "\\n" for i in range(4)),
        encoding="utf-8",
    )
    validation.write_text(
        "".join(json.dumps({"prompt": f"验证问题{i}", "response": f"验证答案{i}"}, ensure_ascii=False) + "\\n" for i in range(2)),
        encoding="utf-8",
    )
    output = tmp_path / "sft.pt"
    import subprocess
    import sys
    subprocess.run([
        sys.executable, "-m", "susu_gpt_zero.sft", "--checkpoint", str(base),
        "--train-jsonl", str(train), "--validation-jsonl", str(validation),
        "--steps", "2", "--batch-size", "2", "--eval-interval", "1",
        "--out", str(output), "--version", "sft-test",
    ], check=True, capture_output=True, text=True)
    saved = torch.load(output, map_location="cpu", weights_only=False)
    assert saved["training"]["stage"] == "supervised_fine_tuning"
    assert saved["training"]["train_sha256"]
    assert saved["training"]["validation_sha256"]
    assert saved["metrics"]["validation_response_tokens"] > 0
    assert (tmp_path / "versions" / "sft-test.pt").is_file()
