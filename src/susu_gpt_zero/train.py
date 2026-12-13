"""Train the randomly initialized TinyGPT baseline with a held-out split."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .data_quality import validate_corpus, validate_manifest
from .evaluation import estimate_loss
from .model import TinyGPT
from .tokenizer import CharTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", type=Path, required=True, help="UTF-8 corpus you have rights to use")
    parser.add_argument("--manifest", type=Path, help="Optional dataset provenance JSON manifest")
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
    parser.add_argument("--resume", type=Path, help="Resume from a SuSu-GPT-Zero checkpoint")
    parser.add_argument("--out", type=Path, default=Path("checkpoints/susu-gpt-zero.pt"))
    args = parser.parse_args()

    if args.steps < 1 or args.batch_size < 1 or args.eval_interval < 1 or args.eval_batches < 1:
        parser.error("steps, batch-size, eval-interval and eval-batches must be positive")
    if not 0.05 <= args.val_fraction <= 0.5:
        parser.error("--val-fraction must be between 0.05 and 0.5")
    if args.block_size < 2 or args.width < 1 or args.layers < 1 or args.heads < 1:
        parser.error("model dimensions must be positive (block-size must be >= 2)")

    raw_text = validate_corpus(args.text, min_characters=args.block_size * 2 + 4)
    manifest = validate_manifest(args.text, args.manifest) if args.manifest else None
    tokenizer = CharTokenizer.from_text(raw_text)
    encoded = torch.tensor(tokenizer.encode(raw_text), dtype=torch.long)
    split_at = int(len(encoded) * (1.0 - args.val_fraction))
    train_data, val_data = encoded[:split_at], encoded[split_at:]
    for name, split in (("training", train_data), ("validation", val_data)):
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

    print(f"device={device} | vocab={len(tokenizer.vocabulary)} | train_chars={len(train_data)} | val_chars={len(val_data)}")
    final_metrics = {}
    for step in range(start_step + 1, start_step + args.steps + 1):
        model.train()
        starts = torch.randint(0, len(train_data) - args.block_size - 1, (args.batch_size,))
        x = torch.stack([train_data[i:i + args.block_size] for i in starts]).to(device)
        y = torch.stack([train_data[i + 1:i + args.block_size + 1] for i in starts]).to(device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == start_step + 1 or step % args.eval_interval == 0 or step == start_step + args.steps:
            final_metrics = estimate_loss(
                model, train_data, val_data, args.block_size,
                batch_size=args.batch_size, batches=args.eval_batches, device=device,
            )
            print(
                f"step {step:6d} | batch_loss {loss.item():.4f} | "
                f"train_loss {final_metrics['train_loss']:.4f} | "
                f"val_loss {final_metrics['validation_loss']:.4f} | "
                f"val_ppl {final_metrics['validation_perplexity']:.2f}"
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format_version": 2,
        "model_state": model.cpu().state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "config": config,
        "tokenizer": tokenizer.to_dict(),
        "step": start_step + args.steps,
        "metrics": final_metrics,
        "training": {
            "seed": args.seed, "corpus": str(args.text),
            "manifest": manifest, "validation_fraction": args.val_fraction,
        },
    }, args.out)
    print(f"checkpoint saved: {args.out}")
    print("Weights were initialized from scratch; this checkpoint contains only this run's learned weights.")
    print("This small baseline is an educational research model, not a general-purpose assistant.")


if __name__ == "__main__":
    main()
