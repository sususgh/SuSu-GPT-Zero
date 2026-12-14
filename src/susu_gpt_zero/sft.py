"""Human-reviewed supervised fine-tuning for an existing scratch-trained SuSu GPT checkpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import torch

from .control import emit_event, wait_if_paused
from .data_quality import sha256_file, validate_manifest
from .model import TinyGPT
from .tokenizer import tokenizer_from_dict
from .versions import register_checkpoint


def load_jsonl(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"dataset not found: {path}")
    records: list[dict[str, str]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
        if not isinstance(item, dict):
            raise ValueError(f"{path}:{line_number}: each record must be a JSON object")
        prompt, response = item.get("prompt"), item.get("response")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{path}:{line_number}: 'prompt' must be a non-empty string")
        if not isinstance(response, str) or not response.strip():
            raise ValueError(f"{path}:{line_number}: 'response' must be a non-empty string")
        records.append({"prompt": prompt.strip(), "response": response.strip()})
    if not records:
        raise ValueError(f"dataset contains no usable records: {path}")
    return records


def encode_sft_record(record: dict[str, str], tokenizer, block_size: int) -> tuple[list[int], list[int]]:
    """Return input ids and next-token labels; prompt targets are masked with -100."""
    prefix = f"### Instruction:
{record['prompt']}
### Response:
"
    prompt_ids = tokenizer.encode(prefix)
    answer_ids = tokenizer.encode(record["response"])
    if not answer_ids:
        raise ValueError("response encodes to no tokens")
    max_total = block_size + 1
    if len(prompt_ids) >= max_total:
        prompt_ids = prompt_ids[-(max_total - 1):]
        answer_ids = answer_ids[:1]
    else:
        answer_ids = answer_ids[:max_total - len(prompt_ids)]
    sequence = prompt_ids + answer_ids
    if len(sequence) < 2:
        raise ValueError("encoded example is too short")
    labels = sequence[1:].copy()
    labels[:max(0, len(prompt_ids) - 1)] = [-100] * max(0, len(prompt_ids) - 1)
    return sequence[:-1], labels


def make_batch(examples: list[tuple[list[int], list[int]]], pad_id: int, device: str):
    width = max(len(inputs) for inputs, _ in examples)
    inputs = torch.full((len(examples), width), pad_id, dtype=torch.long)
    labels = torch.full((len(examples), width), -100, dtype=torch.long)
    for row, (input_ids, target_ids) in enumerate(examples):
        inputs[row, :len(input_ids)] = torch.tensor(input_ids, dtype=torch.long)
        labels[row, :len(target_ids)] = torch.tensor(target_ids, dtype=torch.long)
    return inputs.to(device), labels.to(device)


@torch.no_grad()
def evaluate(model, examples, pad_id: int, batch_size: int, device: str) -> dict[str, float]:
    was_training = model.training
    model.eval()
    total_loss, total_tokens, correct = 0.0, 0, 0
    for start in range(0, len(examples), batch_size):
        x, y = make_batch(examples[start:start + batch_size], pad_id, device)
        logits, loss = model(x, y)
        count = int((y != -100).sum().item())
        if count:
            total_loss += float(loss.item()) * count
            total_tokens += count
            correct += int(((logits.argmax(dim=-1) == y) & (y != -100)).sum().item())
    model.train(was_training)
    if not total_tokens:
        raise ValueError("evaluation dataset contains no response tokens")
    mean_loss = total_loss / total_tokens
    return {
        "validation_loss": mean_loss,
        "validation_accuracy": correct / total_tokens,
        "validation_perplexity": float(torch.exp(torch.tensor(mean_loss)).item()),
        "validation_response_tokens": float(total_tokens),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Scratch-trained SuSu GPT checkpoint")
    parser.add_argument("--train-jsonl", type=Path, required=True, help="JSONL records with prompt and response fields")
    parser.add_argument("--validation-jsonl", type=Path, required=True, help="Separate held-out JSONL instruction set")
    parser.add_argument("--manifest", type=Path, help="Optional approved training-data provenance manifest")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--eval-interval", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--version", default="0.4.0")
    parser.add_argument("--out", type=Path, default=Path("checkpoints/susu-gpt-sft.pt"))
    parser.add_argument("--control-file", type=Path, help="Optional JSON control file for pause/resume/stop")
    parser.add_argument("--events-out", type=Path, help="Optional JSONL event stream for the Control Center")
    parser.add_argument("--control-file", type=Path, help="Optional JSON control file for pause/resume/stop")
    parser.add_argument("--events-out", type=Path, help="Optional JSONL event stream for the Control Center")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.eval_interval) < 1 or args.lr <= 0:
        parser.error("steps, batch-size, eval-interval and learning rate must be positive")
    if args.train_jsonl.resolve() == args.validation_jsonl.resolve():
        parser.error("training and validation JSONL files must be different")

    train_records = load_jsonl(args.train_jsonl)
    validation_records = load_jsonl(args.validation_jsonl)
    manifest = validate_manifest(args.train_jsonl, args.manifest) if args.manifest else None
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    tokenizer = tokenizer_from_dict(checkpoint["tokenizer"])
    config = checkpoint["config"]
    block_size = int(config["block_size"])
    train_examples = [encode_sft_record(item, tokenizer, block_size) for item in train_records]
    validation_examples = [encode_sft_record(item, tokenizer, block_size) for item in validation_records]

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TinyGPT(**config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    pad_id = tokenizer.stoi.get("<unk>", 0)
    metrics_path = args.out.with_suffix(".metrics.jsonl")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text("", encoding="utf-8")

    final_metrics: dict[str, float] = {}
    emit_event(args.events_out, "training_started", mode="sft", version=args.version, total_steps=args.steps, device=device)
    completed_steps = 0
    for step in range(1, args.steps + 1):
        if not wait_if_paused(args.control_file, args.events_out):
            break
        model.train()
        indices = torch.randint(0, len(train_examples), (args.batch_size,)).tolist()
        x, y = make_batch([train_examples[index] for index in indices], pad_id, device)
        logits, loss = model(x, y)
        valid = y != -100
        accuracy = float(((logits.argmax(dim=-1) == y) & valid).sum().item() / max(int(valid.sum().item()), 1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        completed_steps += 1

        if step == 1 or step % args.eval_interval == 0 or step == args.steps:
            final_metrics = evaluate(model, validation_examples, pad_id, args.batch_size, device)
            record = {
                "step": step, "sft_batch_loss": float(loss.item()),
                "sft_batch_response_accuracy": accuracy, **final_metrics,
                "version": args.version, "objective": "response_only_supervised_finetuning",
            }
            with metrics_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "
")
            print(f"step {step:5d} | sft_loss {loss.item():.4f} | val_loss {final_metrics['validation_loss']:.4f} | val_acc {final_metrics['validation_accuracy']:.4f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 4,
        "model_state": model.cpu().state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "config": config,
        "tokenizer": tokenizer.to_dict(),
        "step": int(checkpoint.get("step", 0)) + completed_steps,
        "version": args.version,
        "metrics": final_metrics,
        "training": {
            "stage": "supervised_fine_tuning",
            "objective": "response_only_supervised_finetuning",
            "base_checkpoint": str(args.checkpoint),
            "base_checkpoint_sha256": sha256_file(args.checkpoint),
            "train_jsonl": str(args.train_jsonl),
            "train_sha256": sha256_file(args.train_jsonl),
            "validation_jsonl": str(args.validation_jsonl),
            "validation_sha256": sha256_file(args.validation_jsonl),
            "manifest": manifest,
            "seed": args.seed,
            "records": {"train": len(train_records), "validation": len(validation_records)},
        },
    }
    torch.save(payload, args.out)
    register_checkpoint(args.out, args.version, config, final_metrics, metrics_path)
    emit_event(args.events_out, "training_stopped" if completed_steps < args.steps else "training_completed", completed_steps=completed_steps, checkpoint=str(args.out), metrics=final_metrics)
    emit_event(args.events_out, "training_stopped" if completed_steps < args.steps else "training_completed", completed_steps=completed_steps, checkpoint=str(args.out), metrics=final_metrics)
    print(f"SFT checkpoint saved: {args.out}")
    print("Only response tokens contribute to the supervised loss; base weights originated from the supplied scratch-trained checkpoint.")


if __name__ == "__main__":
    main()
