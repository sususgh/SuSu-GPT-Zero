# SuSu-GPT-Zero

**A from-scratch language-model research project.** The student model begins with randomly initialized weights. It does not load DeepSeek, Qwen, Llama, or any other pretrained checkpoint.

> **Version 0.x is a micro language-model experiment, not a general-purpose conversational AI.** It is intended to validate the training pipeline and research workflow, not to compete with ChatGPT.

## Non-negotiable design rules

- The base/student model is randomly initialized. No pretrained model weights are imported.
- Teacher models may propose examples or critique outputs, but their responses are tagged, reviewed and never silently treated as truth.
- Dataset source, license, privacy review, training configuration, metrics and checkpoints must be traceable.
- Data collection only stages candidate records. It never grants copyright permission or auto-approves content for training.
- Respect privacy, copyright and dataset licenses.

## Windows PowerShell quickstart

Requires Python 3.10+ and PyTorch.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,ui]"
python -m pytest -q

# Stage local .txt/.md files into a review queue (no auto-approval)
python -m susu_gpt_zero.collect --source-dir .\incoming-data --out .\data\staging\review_queue.jsonl

# Train from scratch using the experimental Chinese tokenizer
python -m susu_gpt_zero.train --text .\data\tiny_corpus.txt --tokenizer zh --steps 200 --block-size 32 --version 0.3.0

# Generate text from a saved checkpoint
python -m susu_gpt_zero.infer --checkpoint .\checkpoints\susu-gpt-zero.pt --prompt "人工智能"

# Open the local training dashboard
streamlit run ui/dashboard.py
```

The included corpus is a tiny smoke-test sample, not a useful language dataset. Use only material you have permission to train on.

## Training Control Center

Launch the independent local dashboard:

\`\`\`powershell
python -m pip install -e ".[ui]"
streamlit run ui/dashboard.py
\`\`\`

The Control Center provides:
- Live JSONL telemetry for dataset ingestion, training steps, validation metrics, pause/resume/stop events and process logs.
- Local pretraining launch with configurable corpus, validation corpus, tokenizer, batch size, context length, evaluation interval and checkpoint version.
- Cooperative pause/resume and graceful stop. A stop request is checked between optimizer steps; the trainer writes its current checkpoint before exiting. It is not a hard process kill.
- Teacher API configuration status and request lifecycle events (started/succeeded/failed) when the improvement command is launched from the dashboard.
- Checkpoint registry history, per-language benchmark changes, promotion decisions and category/language regression explanations.

The teacher diagnostic form runs the benchmark/error analysis and, if the three \`SUSU_TEACHER_*\` environment variables are configured, requests candidate examples. Teacher outputs remain untrusted and are written to the human-review queue. The dashboard does not display or persist API secrets.

For manual teacher diagnostics, pass the run's event file to the orchestrator:

\`\`\`powershell
susu-gpt-improve --baseline .\\checkpoints\\susu-gpt-zero.pt --benchmark .\\data\\benchmark_test.jsonl --work-dir .\\runs\\manual-review --events-out .\\runs\\manual-review\\events.jsonl
\`\`\`

The dashboard reads local files under the project directory. Keep the dashboard bound to localhost unless remote access is explicitly secured. Do not expose it directly to the public internet.

## Data collection and quality review

`susu-gpt-stage-data` recursively stages UTF-8 `.txt` and `.md` files from a local directory, removes exact duplicates, computes SHA-256 hashes, and flags short or potentially personal-data-containing records. Every staged record has `approved_for_training: false`. A human must verify provenance, license/permission, privacy and content quality before creating an approved training corpus and manifest.

The checks are safeguards, not legal advice or a guarantee that personal data has been detected.

## Tokenizers and metrics

- `char`: deterministic character-level baseline.
- `zh`: experimental Chinese-aware greedy tokenizer. Frequent adjacent CJK pairs/triples become tokens, with character fallback. It is not a production SentencePiece/BPE tokenizer.
- The trainer accepts a separate `--validation-text` file for a truly independent validation corpus; otherwise it falls back to a deterministic tail split. It records both corpus SHA-256 values in checkpoint metadata.
- Training and validation loss, token accuracy and perplexity are recorded to a JSONL metrics file.
- The training dashboard reads these logs and displays curves.

Token accuracy is next-token exact-match accuracy, not a measure of general reasoning or factual correctness.

## Checkpoints and versions

Each checkpoint stores model weights, optimizer state, tokenizer vocabulary, model configuration, training metadata and evaluation metrics. A `versions.json` registry records version, SHA-256, configuration and metrics.

Resume with the same corpus/tokenizer/model configuration:

```powershell
python -m susu_gpt_zero.train --text .\data\tiny_corpus.txt --tokenizer zh --steps 200 --block-size 32 --resume .\checkpoints\susu-gpt-zero.pt --out .\checkpoints\susu-gpt-zero-v2.pt --version 0.3.1
```

## Supervised fine-tuning (SFT)

SFT starts from an existing SuSu GPT checkpoint that was trained from random initialization. It does not import teacher-model weights. The JSONL dataset uses one object per line with non-empty `prompt` and `response` strings. Only response-token targets contribute to the supervised loss; instruction/prompt tokens are masked. Training and validation files must be separate.

Example record:

```json
{"prompt":"用中文解释什么是递归。","response":"递归是一种……"}
```

Run response-only SFT:

```powershell
susu-gpt-sft --checkpoint .\\checkpoints\\susu-gpt-zero.pt --train-jsonl .\\data\\sft_train.jsonl --validation-jsonl .\\data\\sft_validation.jsonl --steps 200 --batch-size 4 --version 0.4.0 --out .\\checkpoints\\susu-gpt-sft.pt
```

The SFT checkpoint records the base checkpoint hash, training/validation dataset hashes, record counts, metrics and version archive. This is a supervised fine-tuning foundation, not evidence of GPT-5/GPT-6-level capability. Dataset rights, provenance and human review remain the operator's responsibility.

## Held-out Benchmark Lab

The benchmark runner evaluates a saved SuSu GPT checkpoint against a separate JSONL test set. It reports exact-match accuracy and diagnostic character F1 overall and by category: `math`, `programming`, `chinese`, and `reasoning`.

Each JSONL line must contain:
```json
{"category":"math","prompt":"What is 1 + 1? Reply with only the result.","reference":"2"}
{"category":"programming","prompt":"What does Python len('abc') return? Reply with only the result.","reference":"3"}
{"category":"chinese","prompt":"用一句话解释递归。","reference":"递归是函数或过程调用自身的一种方法。"}
{"category":"reasoning","prompt":"All roses are flowers. Are all roses plants? Reply yes or no.","reference":"yes"}
```

These lines illustrate the format only; create a separately curated, rights-cleared evaluation set with verified references. Do not copy evaluation items into training/SFT data. Keep benchmark files read-only and restrict access to answer keys where appropriate.

Run evaluation:
```powershell
susu-gpt-benchmark --checkpoint .\\checkpoints\\susu-gpt-sft.pt --dataset .\\data\\benchmark_test.jsonl --out .\\reports\\benchmark.json --max-new-tokens 96
```

The report records checkpoint and dataset SHA-256 hashes, per-category sample counts, exact-match accuracy, character F1, and individual predictions. Exact match is intentionally strict; character F1 is only a surface-overlap diagnostic and does not establish semantic correctness. The current benchmark is a small-model research instrument, not a GPT-5/GPT-6 capability certification.

## Autonomous Coding Agent

The guarded agent loop is available as susu-gpt-agent. Its orchestration API accepts a planner callback and a repair callback, so a model adapter can be connected without coupling the agent to a specific teacher provider.

The loop is:
1. Receive a task with acceptance criteria and an optional required language.
2. Ask the planner adapter to choose a supported language and produce source code.
3. Execute only through the disposable Docker sandbox in compiler_lab.
4. Pass compiler/runtime output to the repair adapter for a bounded number of repair attempts.
5. If the acceptance output matches, stage a programming SFT candidate in JSONL with human_approved=false, training_eligible=false, and approved_for_training=false.
6. If it does not pass, retain the failure diagnostics in the event log and mark the task for human review.

CLI smoke-test mode uses a supplied source file and intentionally has no model-backed repair adapter. It validates sandbox execution and candidate staging; it is not an autonomous model integration:

\`\`\`powershell
susu-gpt-agent --task .\\examples\\coding-task.json --source .\\examples\\hello.py
\`\`\`

Example task:
\`\`\`json
{"task_id":"hello-python","description":"Print Hello SuSu","acceptance_stdout":"Hello SuSu\\n","language":"python","max_repair_attempts":2,"timeout_seconds":8}
\`\`\`

The Python API is the integration point for an actual model:
- planner(task) -> (language, source_code)
- repairer(task, source_code, sandbox_result, attempt) -> (repaired_source, diagnosis)
- run_agent(...) -> AgentResult

The agent does not silently trust teacher/model output. It does not execute generated code on the host. A passing program only creates an unapproved candidate; a human must review correctness, provenance, licensing and safety before training.

## Polyglot Coding Lab

Programming evaluation is language-aware. Every `programming` benchmark JSONL record must include a `language` slug. Reports include both programming-category metrics and per-language metrics.

Initial language coverage:
| Slug | Language |
|---|---|
| `python` | Python |
| `c` / `cpp` | C / C++ |
| `csharp` | C# |
| `java` | Java |
| `javascript` / `typescript` | JavaScript / TypeScript |
| `go` / `rust` | Go / Rust |
| `php` / `ruby` | PHP / Ruby |
| `swift` / `kotlin` | Swift / Kotlin |
| `sql` / `bash` | SQL / Bash |
| `html_css` | HTML / CSS |

Example:
```json
{"category":"programming","language":"cpp","prompt":"What does std::vector provide in C++?","reference":"A dynamically resizable sequence container."}
{"category":"programming","language":"rust","prompt":"What is ownership in Rust?","reference":"A set of rules governing memory management."}
```

This first step adds language taxonomy and language-specific scoring. It does not claim the model already knows or can execute these languages. Compiler-backed execution, sandboxing, language-specific curriculum, code repair and cross-language translation are later milestones. Never execute untrusted generated code on the host; use isolated, resource-limited sandboxes.

## Self-Improvement Engine

The orchestration command connects benchmark diagnosis, optional teacher-assisted candidate generation, human review, SFT, challenger evaluation and gated version promotion.

### 1. Diagnose and optionally request teacher candidates

Configure an OpenAI-compatible provider through environment variables (never put API keys in source files or command history):

```powershell
$env:SUSU_TEACHER_BASE_URL = "https://your-provider.example/v1"
$env:SUSU_TEACHER_MODEL = "your-model-id"
$env:SUSU_TEACHER_API_KEY = "your-secret"
susu-gpt-improve --baseline .\\checkpoints\\susu-gpt-zero.pt --benchmark .\\data\\benchmark_test.jsonl --work-dir .\\self_improvement
```

The engine writes a baseline report, ranks weak benchmark categories and, if configured, asks the teacher for new original examples. It stores proposals in `teacher-review-queue.jsonl`. Teacher output is untrusted: candidates are deduplicated and quality-flagged, but never auto-approved.

### 2. Human approval gate

Review each proposal for correctness, rights/provenance, privacy and safety. Create a separate approved SFT JSONL containing only accepted `prompt`/`response` records. Create a manifest with the required fields `dataset_name`, `source`, `license`, `sha256`, `approved_for_training: true`, `pii_reviewed: true`, and `human_reviewed: true`. The SHA-256 must match the approved JSONL file. Keep SFT validation and benchmark files separate.

### 3. Train, compare and promote

```powershell
susu-gpt-improve --baseline .\\checkpoints\\susu-gpt-zero.pt --benchmark .\\data\\benchmark_test.jsonl --work-dir .\\self_improvement --approved-train-jsonl .\\data\\approved_sft.jsonl --approved-manifest .\\data\\approved_sft.manifest.json --validation-jsonl .\\data\\sft_validation.jsonl --train-steps 200 --batch-size 4 --version 0.5.0 --min-gain 0.01 --max-category-drop 0
```

Training starts only when a separate approved dataset and verified manifest are supplied. The engine creates a candidate checkpoint, evaluates baseline and candidate on the same held-out benchmark, and writes a promotion report. The default policy requires an overall exact-match gain and no category regression. Only a passing candidate updates `active-version.json`; the baseline checkpoint is never overwritten.

Artifacts include `baseline-report.json`, `error-analysis.json`, optional `teacher-review-queue.jsonl`, `promotion-report.json`, and `active-version.json`. This is a conservative first orchestration loop. Exact-match scoring is a limited proxy; production promotion should use larger, contamination-controlled test sets, confidence intervals, task-specific execution tests and human review.

## Code Intelligence Lab

Three focused labs extend the programming curriculum:

1. **Cross-language translation** — task records specify source/target languages, a shared problem statement, both implementations and expected output fixtures. Both implementations must pass the same fixtures in the isolated runner. The current cross-language translation task schema still supports no-input programs; the compiler runner now accepts stdin/stdout fixtures for the autonomous coding agent.
2. **Compiler lab** — runs Python, JavaScript, C, C++, Java, Go and Rust in disposable Docker containers with networking disabled, read-only source mounts, dropped Linux capabilities, non-root UID, process/memory/CPU limits and timeouts. Docker must be installed. Pull and pin trusted compiler images before use; production deployment should pin image digests and use an additional hardened runtime (e.g. gVisor or Kata).
3. **Bug injection and repair** — deterministic, explainable mutations generate faulty examples and preserve original source as the expected repair. Every generated example remains unapproved and ineligible for training until reviewed.

Run a source file in the sandbox:
```powershell
susu-gpt-code-run --language cpp --source .\\examples\\main.cpp --timeout 8
```

Compiler execution is never performed directly on the host. Do not mount credentials, home directories, Docker sockets, or network access into compiler containers. The current mutation catalogue is intentionally small and should expand with unit-test-backed examples. Translation task JSON uses `task_id`, `specification`, `source_language`, `target_language`, `source_code`, `target_code`, and `cases` (each case has expected `stdout`).


## Native SuSu GPT Coding Brain

The autonomous coding agent can now load a local SuSu GPT checkpoint directly with `--checkpoint`. The checkpoint's own Transformer weights generate the initial language/source response and then receive compiler/runtime stdout and stderr for bounded repair attempts. No teacher endpoint is called and there is no silent fallback to an external model.

Example:
```powershell
susu-gpt-agent --task .\\examples\\coding-task.json --checkpoint .\\checkpoints\\susu-gpt-zero.pt --max-new-tokens 384
```

The native model must emit the structured format `LANGUAGE: <slug>` followed by `SOURCE:` and a complete program, ending with `<END>`. Supported native coding languages currently align with the compiler lab: Python, JavaScript, C, C++, Java, Go and Rust. If the task specifies a language, the model's selection must match it. The model's selected language is retained for repair prompts.

Important research limitation: the current TinyGPT is a small, randomly initialized baseline. Loading its checkpoint proves that its own weights participate in generation; it does not imply useful coding competence. The tokenizer must contain the prompt characters, and the model must have been trained on code/task-format examples. Out-of-vocabulary prompts and malformed generations fail explicitly. A successful single stdout fixture is only a smoke test, not a substitute for an independent unit-test suite.

Native model output is always executed only by the isolated Docker compiler lab. The task JSON may include a `test_cases` array of independent `{stdin, stdout}` fixtures; every fixture must pass before a candidate is staged. Passing candidates are stored as unapproved review records. Full attempt histories, including source and compiler feedback, are written separately to `successes.jsonl` or `failures.jsonl` for analysis; neither store is automatically ingested into SFT. Neither successful nor failed examples enter SFT automatically. Human review, provenance checks, and a separately approved training manifest remain mandatory. Teacher APIs remain optional curriculum/teaching aids and are not used by this native coding path.

## Teacher-assisted learning boundary

Teacher responses can be requested through the optional OpenAI-compatible HTTPS client in the Self-Improvement Engine. They are stored in a separate review queue and are never eligible for training until a human checks correctness, provenance, privacy and safety, then creates a separately approved dataset with a matching SHA-256 manifest.

## Current milestones

- [x] Randomly initialized decoder-only Transformer.
- [x] Character tokenizer and experimental Chinese-aware tokenizer.
- [x] Training loop with held-out or separate independent validation, loss, token accuracy and perplexity.
- [x] JSONL training metrics for visualization.
- [x] Checkpoint resume and SHA-256 version registry.
- [x] Local data staging, deduplication and review flags.
- [x] Teacher-response review queue with no automatic training ingestion.
- [x] Evidence-led curriculum planner for selecting weak benchmark areas.
- [x] Basic inference CLI and Streamlit monitoring dashboard.
- [ ] Execute CI for the latest branch head and fix any failures before merge.\n- [x] Add a native checkpoint-backed coding planner/repair adapter; validate competence separately with held-out coding benchmarks.
- [ ] Curate large, rights-cleared Chinese/English corpora and independent test sets.
- [x] Implement response-only supervised fine-tuning from a scratch-trained checkpoint, with a separate held-out instruction set and provenance hashes.
- [x] Add an optional OpenAI-compatible teacher API client behind explicit environment configuration; provider-side rate limits still apply.
- [x] Add initial category- and language-aware math/programming/Chinese/reasoning benchmark runner; larger contamination-controlled test sets remain future work.
- [ ] Add independent chat UI, retrieval-backed knowledge base and permissioned web search.
- [ ] Design SuSu GPT-2 multimodal training and safe tool execution.

## License

MIT applies to original code in this repository. It does not grant rights to third-party datasets; each dataset retains its own license and provenance.
