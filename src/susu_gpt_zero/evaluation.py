"""Held-out loss, token accuracy and perplexity evaluation."""
from __future__ import annotations

import torch

@torch.no_grad()
def estimate_loss(model, train_data: torch.Tensor, val_data: torch.Tensor,
                  block_size: int, batch_size: int = 16, batches: int = 20,
                  device: str = "cpu") -> dict[str, float]:
    was_training = model.training
    model.eval()
    result: dict[str, float] = {}
    for name, data in (("train", train_data), ("validation", val_data)):
        if len(data) <= block_size + 1:
            raise ValueError(f"{name} split is too small for block_size={block_size}")
        losses = []
        correct = 0
        total = 0
        for _ in range(batches):
            starts = torch.randint(0, len(data) - block_size - 1, (batch_size,))
            x = torch.stack([data[i:i + block_size] for i in starts]).to(device)
            y = torch.stack([data[i + 1:i + block_size + 1] for i in starts]).to(device)
            logits, loss = model(x, y)
            losses.append(float(loss.item()))
            correct += int((logits.argmax(dim=-1) == y).sum().item())
            total += y.numel()
        mean_loss = sum(losses) / len(losses)
        result[f"{name}_loss"] = mean_loss
        result[f"{name}_accuracy"] = correct / max(total, 1)
        result[f"{name}_perplexity"] = float(torch.exp(torch.tensor(mean_loss)).item())
    model.train(was_training)
    return result
