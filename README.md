# SuSu-GPT-Zero

**A from-scratch language-model research project.** The model starts from randomly initialized weights; it does not load DeepSeek, Qwen, Llama, or any other pretrained checkpoint.

> Research prototype, not a ChatGPT-level assistant. The first milestone is a reproducible tiny character-level Transformer that can be trained on a user-provided text corpus.

## Principles

- Random initialization only for the base model.
- Transparent datasets, training configuration, checkpoints, and evaluation.
- No silent ingestion of generated answers as ground truth.
- Keep pretrained-model fine-tuning out of the zero-pretraining path.
- Respect dataset licenses, privacy, and provenance.

## Quickstart

Requires Python 3.10+ and PyTorch.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
python -m pip install -e .
python -m susu_gpt_zero.train --text data/tiny_corpus.txt --steps 500
```

The included sample corpus is deliberately tiny and educational. Replace it with text you have permission to use. Training quality depends on corpus size and quality.

## First milestone

- [x] Define a no-pretrained-checkpoint project boundary.
- [x] Implement a minimal randomly initialized causal Transformer.
- [x] Implement a transparent character tokenizer.
- [x] Implement a small training loop and checkpoint saving.
- [ ] Add dataset provenance manifests and validation.
- [ ] Add held-out evaluation and regression tests.
- [ ] Add inference CLI and OpenAI-compatible API.
- [ ] Add larger-scale tokenizer and distributed training experiments.

## License

MIT for the original code in this repository. This does not grant rights to third-party datasets; each dataset must retain its own license and provenance.
