# SuSu-GPT-Zero

**A from-scratch language-model research project.** The student model begins with randomly initialized weights. It does not load DeepSeek, Qwen, Llama, or any other pretrained checkpoint.

> This is an early research baseline, not a ChatGPT-level assistant. The goal is to build the complete training stack transparently, one validated milestone at a time.

## Non-negotiable design rules

- The base/student model is randomly initialized. No pretrained model weights are imported.
- Teacher models, if later connected, may help propose examples or critique outputs; teacher outputs must be provenance-tagged, reviewed, and never silently treated as truth.
- Dataset source, license, privacy review, training configuration, evaluation metrics, and checkpoints must be traceable.
- Keep the from-scratch pretraining path separate from any future adapter/fine-tuning path.
- Respect privacy, copyright, and dataset licenses.

## Quickstart (Windows PowerShell)

Requires Python 3.10+ and PyTorch.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest -q
python -m susu_gpt_zero.train --text data/tiny_corpus.txt --steps 200 --block-size 32
python -m susu_gpt_zero.infer --checkpoint checkpoints/susu-gpt-zero.pt --prompt "The "
```

The included corpus is only a tiny smoke-test sample. It is not enough to produce useful language ability. Replace it only with data you have the right to use.

## Dataset provenance gate

For any curated corpus, create a JSON manifest next to it, for example:

```json
{
  "dataset_name": "my-curated-corpus",
  "source": "documented source or collection method",
  "license": "license identifier or explicit permission",
  "sha256": "SHA256_OF_THE_EXACT_TEXT_FILE",
  "approved_for_training": true,
  "pii_reviewed": true
}
```

Then train with `--manifest path/to/manifest.json`. The trainer verifies the hash and refuses a manifest that is not explicitly approved or privacy-reviewed. This gate is a basic workflow safeguard, not a legal or privacy certification.

## Current engineering milestones

- [x] Public project boundary: random initialization only.
- [x] Minimal decoder-only causal Transformer.
- [x] Deterministic character tokenizer.
- [x] Training loop and checkpoint output.
- [x] Dataset provenance/hash validation module.
- [x] Held-out validation loss and perplexity reporting.
- [x] Resume training from a compatible checkpoint.
- [x] Basic checkpoint inference CLI.
- [x] GitHub Actions test workflow.
- [ ] Execute CI and fix any failures before calling this release verified.
- [ ] Build a curated Chinese/English corpus with documented rights and a train/validation/test split.
- [ ] Add instruction-format data, teacher review records, and a supervised fine-tuning stage for SuSu GPT-1.
- [ ] Add math/programming benchmarks and contamination checks.
- [ ] Add independent chat UI, retrieval-backed knowledge base, and explicitly permissioned web-search tools.
- [ ] Design SuSu GPT-2 multimodal inputs, reasoning/task-planning evaluation, and safe tool execution.

## Roadmap

### SuSu GPT-1
A stronger text-only student model trained from scratch, followed by supervised instruction tuning on approved examples. Add math and programming curricula, teacher-assisted data review, retrieval, and controlled tool interfaces only after baseline evaluation is stable.

### SuSu GPT-2
A later multimodal foundation-model research track: image/text data pipelines, modality-specific encoders, reasoning and planning evaluations, tool-use sandboxes, multi-teacher cross-evaluation, and versioned continual training. This is a substantial research and compute step, not a simple upgrade toggle.

## License

MIT applies to original code in this repository. It does not grant rights to third-party datasets; every dataset retains its own license and provenance.
