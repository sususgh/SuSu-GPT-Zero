"""Train the randomly initialized TinyGPT baseline and record reproducible metrics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .control import emit_event, wait_if_paused
from .data_quality import sha256_file, validate_corpus, validate_manifest
from .evaluation import estimate_loss
from .model import TinyGPT
from .tokenizer import CharTokenizer, ChineseTokenizer
from .versions import register_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", type=Path, required=True, help="UTF-8 corpus you have rights to use")
    parser.add_argument("--manifest", type=Path, help="Optional approved dataset provenance JSON")
    parser.add_argument("--validation-text", type=Path, help="Independent UTF-8 validation corpus; if omitted, a tail split is used")
    parser.add_argument("--tokenizer", choices=("char", "zh"), default="zh")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--eval-interval", type=int, default=50)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path, help="Resume from a compatible SuSu-GPT-Zero checkpoint")
    parser.add_argument("--out", type=Path, default=Path("checkpoints/susu-gpt-zero.pt"))
    parser.add_argument("--metrics-out", type=Path, help="JSONL metrics log; defaults beside checkpoint")
    parser.add_argument("--version", default="0.1.0", help="Human-readable experiment version")
    parser.add_argument("--control-file", type=Path, help="Optional JSON control file for pause/resume/stop")
    parser.add_argument("--events-out", type=Path, help="Optional JSONL event stream for the Control Center")
    parser.add_argument("--control-file", type=Path, help="Optional JSON control file for pause/resume/stop")
    parser.add_argument("--events-out", type=Path, help="Optional JSONL event stream for the Control Center")
    args = parser.parse_args()

    if args.steps < 1 or args.batch_size < 1 or args.eval_interval < 1 or args.eval_batches < 1:
        parser.error("steps, batch-size, eval-interval and eval-batches must be positive")
    if not 0.05 <= args.val_fraction <= 0.5:
        parser.error("--val-fraction must be between 0.05 and 0.5")
    if args.block_size < 2 or args.width < 1 or args.layers < 1 or args.heads < 1:
        parser.error("model dimensions must be positive (block-size must be >= 2)")

    raw_text = validate_corpus(args.text, min_characters=args.block_size * 2 + 4)
    manifest = validate_manifest(args.text, args.manifest) if args.manifest else None
    if args.validation_text:
        if args.validation_text.resolve() == args.text.resolve():
            parser.error("--validation-text must be a separate file from --text")
        train_text = raw_text
        val_text = validate_corpus(args.validation_text, min_characters=args.block_size + 2)
    else:
        split_at = int(len(raw_text) * (1.0 - args.val_fraction))
        train_text, val_text = raw_text[:split_at], raw_text[split_at:]
    tokenizer = ChineseTokenizer.from_text(train_text) if args.tokenizer == "zh" else CharTokenizer.from_text(train_text)
    train_ids = torch.tensor(tokenizer.encode(train_text), dtype=torch.long)
    val_ids = torch.tensor(tokenizer.encode(val_text), dtype=torch.long)
    for name, split in (("training", train_ids), ("validation", val_ids)):
        if len(split) <= args.block_size + 1:
            parser.error(f"{name} split is too short for block size {args.block_size}")

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = {
        "vocab_size": len(tokenizer.vocabulary), "block_size": args.block_size,
        "width": args.width, "layers": args.layers, "heads": args.heads,
    }
    model = TinyGPT(**config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    start_step = 0

    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        if checkpoint.get("tokenizer") != tokenizer.to_dict() or checkpoint.get("config") != config:
            parser.error("resume checkpoint tokenizer/model config does not match this run")
        model.load_state_dict(checkpoint["model_state"])
        if "optimizer_state" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_step = int(checkpoint.get("step", 0))
        print(f"resumed from step {start_step}")

    metrics_path = args.metrics_out or args.out.with_suffix(".metrics.jsonl")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.touch(exist_ok=True)
    print(f"device={device} | tokenizer={args.tokenizer} | vocab={len(tokenizer.vocabulary)} | train_tokens={len(train_ids)} | val_tokens={len(val_ids)}")
    final_metrics = {}
    emit_event(args.events_out, "training_started", mode="pretrain", version=args.version, total_steps=args.steps, start_step=start_step, device=device, tokenizer=args.tokenizer)
    completed_steps = 0
    for step in range(start_step + 1, start_step + args.steps + 1):
        if not wait_if_paused(args.control_file, args.events_out):
            break
        model.train()
        starts = torch.randint(0, len(train_ids) - args.block_size - 1, (args.batch_size,))
        x = torch.stack([train_ids[i:i + args.block_size] for i in starts]).to(device)
        y = torch.stack([train_ids[i + 1:i + args.block_size + 1] for i in starts]).to(device)
        logits, loss = model(x, y)
        accuracy = float((logits.argmax(dim=-1) == y).float().mean().item())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        completed_steps += 1

        if step == start_step + 1 or step % args.eval_interval == 0 or step == start_step + args.steps:
            final_metrics = estimate_loss(
                model, train_ids, val_ids, args.block_size,
                batch_size=args.batch_size, batches=args.eval_batches, device=device,
            )
            record = {
                "step": step, "batch_loss": float(loss.item()), "batch_accuracy": accuracy,
                **final_metrics, "version": args.version,
            }
            with metrics_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "
")
            print(
                f"step {step:6d} | batch_loss {loss.item():.4f} | "
                f"val_loss {final_metrics['validation_loss']:.4f} | "
                f"val_acc {final_metrics['validation_accuracy']:.4f} | "
                f"val_ppl {final_metrics['validation_perplexity']:.2f}"
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_payload = {
        "format_version": 3,
        "model_state": model.cpu().state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "config": config,
        "tokenizer": tokenizer.to_dict(),
        "step": start_step + completed_steps,
        "metrics": final_metrics,
        "version": args.version,
        "training": {
            "seed": args.seed, "corpus": str(args.text), "manifest": manifest,
            "corpus_sha256": sha256_file(args.text),
            "validation_corpus": str(args.validation_text) if args.validation_text else None,
            "validation_sha256": sha256_file(args.validation_text) if args.validation_text else None,
            "validation_fraction": args.val_fraction, "tokenizer_type": args.tokenizer,
        },
    }
    torch.save(checkpoint_payload, args.out)
    register_checkpoint(args.out, args.version, config, final_metrics, metrics_path)
    emit_event(args.events_out, "training_stopped" if completed_steps < args.steps else "training_completed", completed_steps=completed_steps, checkpoint=str(args.out), metrics=final_metrics)
    emit_event(args.events_out, "training_stopped" if completed_steps < args.steps else "training_completed", completed_steps=completed_steps, checkpoint=str(args.out), metrics=final_metrics)
    print(f"checkpoint saved: {args.out}")
    print(f"metrics log: {metrics_path}")
    print("Weights were initialized from scratch; this checkpoint contains only this run's learned weights.")
    print("This small baseline is an educational research model, not a general-purpose assistant.")


if __name__ == "__main__":
    main()
