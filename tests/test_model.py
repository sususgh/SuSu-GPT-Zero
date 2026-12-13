import torch

from susu_gpt_zero.model import TinyGPT


def test_forward_and_loss():
    model = TinyGPT(vocab_size=32, block_size=16, width=32, layers=1, heads=4)
    tokens = torch.randint(0, 32, (2, 8))
    logits, loss = model(tokens, tokens)
    assert logits.shape == (2, 8, 32)
    assert loss is not None and torch.isfinite(loss)


def test_generation_preserves_prefix():
    model = TinyGPT(vocab_size=16, block_size=8, width=16, layers=1, heads=4)
    prefix = torch.tensor([[1, 2, 3]])
    generated = model.generate(prefix.clone(), max_new_tokens=2)
    assert generated.shape == (1, 5)
    assert torch.equal(generated[:, :3], prefix)
