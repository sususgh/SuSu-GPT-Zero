"""Train TinyGPT from random initialization on a plain-text corpus."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .model import TinyGPT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", type=Path, required=True, help="UTF-8 text file you have rights to use")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("checkpoints/tiny-gpt.pt"))
    args = parser.parse_args()

    if args.steps < 1 or args.batch_size < 1:
        parser.error("--steps and --batch-size must be positive")
    text = args.text.read_text(encoding="utf-8")
    if len(text) < args.block_size + 2:
        parser.error("corpus is too short for the selected block size")

    torch.manual_seed(args.seed)
    vocab = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(vocab)}
    itos = {i: ch for ch, i in stoi.items()}
    data = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)
    split = max(args.block_size + 1, int(0.9 * len(data)))
    train_data = data[:split]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TinyGPT(len(vocab), args.block_size, args.width, args.layers, args.heads).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    model.train()
    for step in range(1, args.steps + 1):
        starts = torch.randint(0, len(train_data) - args.block_size - 1, (args.batch_size,))
        x = torch.stack([train_data[i:i + args.block_size] for i in starts]).to(device)
        y = torch.stack([train_data[i + 1:i + args.block_size + 1] for i in starts]).to(device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 50 == 0:
            print(f"step {step:5d}/{args.steps} | train_loss {loss.item():.4f} | device {device}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state": model.cpu().state_dict(),
        "config": {"vocab_size": len(vocab), "block_size": args.block_size,
                   "width": args.width, "layers": args.layers, "heads": args.heads},
        "stoi": stoi, "itos": itos,
        "training": {"steps": args.steps, "seed": args.seed, "corpus": str(args.text)},
    }, args.out)
    print(f"checkpoint saved: {args.out}")
    print("Note: this is a tiny educational model, not a capable general-purpose assistant.")


if __name__ == "__main__":
    main()
