"""Generate text from a SuSu-GPT-Zero checkpoint."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .model import TinyGPT
from .tokenizer import CharTokenizer

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    args = parser.parse_args()
    if args.max_new_tokens < 1 or args.temperature <= 0:
        parser.error("--max-new-tokens must be positive and --temperature must be > 0")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    tokenizer = CharTokenizer.from_dict(checkpoint["tokenizer"])
    config = checkpoint["config"]
    model = TinyGPT(**config)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    try:
        prompt_ids = tokenizer.encode(args.prompt)
    except ValueError as exc:
        parser.error(str(exc))
    tokens = torch.tensor([prompt_ids], dtype=torch.long)
    generated = model.generate(tokens, args.max_new_tokens, args.temperature)[0].tolist()
    print(tokenizer.decode(generated))

if __name__ == "__main__":
    main()
