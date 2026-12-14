"""Auditable self-improvement orchestration with human approval and gated promotion.

The engine never trains on raw teacher output, never edits the baseline checkpoint,
and never promotes a candidate unless the same held-out benchmark is passed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import urllib.error
import urllib.request

from .benchmark import run_benchmark
from .control import emit_event
from .data_quality import review_text, sha256_file, validate_manifest

CATEGORIES = {"math", "programming", "chinese", "reasoning"}


def analyze_errors(report: dict) -> list[dict]:
    """Rank weak areas using exact-match failures; never use answers as training data."""
    predictions = report.get("metadata", {}).get("predictions", [])
    groups: dict[str, dict] = {}
    for item in predictions:
        category = item.get("category", "unknown")
        group = groups.setdefault(category, {"category": category, "samples": 0, "errors": 0, "failed_prompts": []})
        group["samples"] += 1
        if _normalize(item.get("prediction", "")) != _normalize(item.get("reference", "")):
            group["errors"] += 1
            group["failed_prompts"].append(item.get("prompt", ""))
    ranked = []
    for group in groups.values():
        group["error_rate"] = group["errors"] / group["samples"] if group["samples"] else 0.0
        ranked.append(group)
    return sorted(ranked, key=lambda x: (-x["error_rate"], -x["errors"], x["category"]))


def _normalize(value: str) -> str:
    return re.sub(r"[\s\W_]+", "", value.casefold(), flags=re.UNICODE)


def _fingerprint(prompt: str, response: str) -> str:
    normalized = _normalize(prompt) + "|" + _normalize(response)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def validate_candidate(record: dict) -> list[str]:
    issues = []
    if not isinstance(record.get("prompt"), str) or not record["prompt"].strip():
        issues.append("missing_prompt")
    if not isinstance(record.get("response"), str) or not record["response"].strip():
        issues.append("missing_response")
    if record.get("category") not in CATEGORIES:
        issues.append("invalid_category")
    if record.get("language") and record.get("category") != "programming":
        issues.append("language_only_allowed_for_programming")
    if record.get("category") == "programming" and not record.get("language"):
        issues.append("programming_language_required")
    if not issues:
        for field in ("prompt", "response"):
            quality = review_text(record[field])
            issues.extend(f"quality:{field}:{flag}" for flag in quality["flags"])
    return issues


def build_review_queue(candidates: list[dict], output: Path) -> dict:
    """Deduplicate and flag candidates. This function can never approve data."""
    seen: set[str] = set()
    queue = []
    for item in candidates:
        issues = validate_candidate(item)
        fingerprint = _fingerprint(str(item.get("prompt", "")), str(item.get("response", "")))
        if fingerprint in seen:
            issues.append("duplicate_candidate")
        seen.add(fingerprint)
        hard_errors = [issue for issue in issues if not issue.startswith("quality:")]
        quality_flags = [issue for issue in issues if issue.startswith("quality:") or issue == "duplicate_candidate"]
        queue.append({
            **item,
            "candidate_sha256": fingerprint,
            "quality_issues": sorted(set(quality_flags)),
            "validation_errors": sorted(set(hard_errors)),
            "human_approved": False,
            "training_eligible": False,
            "review_status": "rejected" if hard_errors else "pending_human_review",
        })
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for item in queue:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    return {"candidates": len(queue), "pending": sum(x["review_status"] == "pending_human_review" for x in queue),
            "rejected": sum(x["review_status"] == "rejected" for x in queue),
            "auto_approved": 0, "path": str(output)}


def request_teacher_candidates(endpoint: str, model: str, api_key: str,
                               weak_areas: list[dict], limit: int = 8) -> list[dict]:
    """Call an OpenAI-compatible chat-completions endpoint; secrets are never persisted."""
    if not endpoint.startswith("https://"):
        raise ValueError("teacher endpoint must use HTTPS")
    payload = {
        "model": model,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": (
                "Create original teaching examples for a small language-model training review queue. "
                "Return a JSON object with a candidates array. Each candidate must have category, prompt, response; "
                "for programming include language. Do not copy benchmark questions or reveal answer keys."
            )},
            {"role": "user", "content": json.dumps({
                "weak_areas": [{"category": x["category"], "error_rate": x["error_rate"],
                                "failed_prompt_topics": x["failed_prompts"][:3]} for x in weak_areas],
                "candidate_limit": limit,
                "allowed_categories": sorted(CATEGORIES),
            }, ensure_ascii=False)},
        ],
        "response_format": {"type": "json_object"},
    }
    request = urllib.request.Request(
        endpoint.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            result = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"teacher API request failed: {exc}") from exc
    content = result["choices"][0]["message"]["content"]
    parsed = json.loads(content)
    candidates = parsed.get("candidates", []) if isinstance(parsed, dict) else parsed
    if not isinstance(candidates, list):
        raise ValueError("teacher response must contain a JSON candidate array")
    return candidates[:limit]


def compare_and_promote(baseline: dict, candidate: dict, min_gain: float = 0.0,
                        max_category_drop: float = 0.0) -> dict:
    """Conservative gate: overall gain and no category regression beyond tolerance."""
    base_score = baseline["overall"]["exact_match_accuracy"]
    new_score = candidate["overall"]["exact_match_accuracy"]
    regressions = {}
    for category, base_metrics in baseline.get("categories", {}).items():
        new_metrics = candidate.get("categories", {}).get(category)
        if new_metrics is None:
            regressions[category] = "missing_category"
        elif base_metrics["exact_match_accuracy"] - new_metrics["exact_match_accuracy"] > max_category_drop:
            regressions[category] = {
                "baseline": base_metrics["exact_match_accuracy"],
                "candidate": new_metrics["exact_match_accuracy"],
            }
    language_changes = {}
    language_regressions = {}
    for language, base_metrics in baseline.get("languages", {}).items():
        new_metrics = candidate.get("languages", {}).get(language)
        if new_metrics is None:
            language_regressions[language] = "missing_language"
            continue
        delta = new_metrics["exact_match_accuracy"] - base_metrics["exact_match_accuracy"]
        language_changes[language] = {
            "baseline_accuracy": base_metrics["exact_match_accuracy"],
            "candidate_accuracy": new_metrics["exact_match_accuracy"],
            "absolute_gain": delta,
        }
        if -delta > max_category_drop:
            language_regressions[language] = {
                "baseline": base_metrics["exact_match_accuracy"],
                "candidate": new_metrics["exact_match_accuracy"],
            }
    gain = new_score - base_score
    approved = gain >= min_gain and not regressions and not language_regressions
    return {
        "promoted": approved,
        "baseline_accuracy": base_score,
        "candidate_accuracy": new_score,
        "absolute_gain": gain,
        "category_regressions": regressions,
        "language_changes": language_changes,
        "language_regressions": language_regressions,
        "reason": "promotion_gate_passed" if approved else "promotion_gate_failed",
    }


def write_active_version(path: Path, checkpoint: Path, comparison: dict) -> None:
    if not comparison.get("promoted"):
        raise ValueError("refusing to update active version: promotion gate failed")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "checkpoint": str(checkpoint.resolve()),
        "sha256": sha256_file(checkpoint),
        "comparison": comparison,
    }, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("self_improvement"))
    parser.add_argument("--teacher-endpoint", default=os.getenv("SUSU_TEACHER_BASE_URL"))
    parser.add_argument("--teacher-model", default=os.getenv("SUSU_TEACHER_MODEL"))
    parser.add_argument("--teacher-api-key-env", default="SUSU_TEACHER_API_KEY")
    parser.add_argument("--teacher-limit", type=int, default=8)
    parser.add_argument("--approved-train-jsonl", type=Path)
    parser.add_argument("--approved-manifest", type=Path)
    parser.add_argument("--validation-jsonl", type=Path)
    parser.add_argument("--train-steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--version", default="candidate-0.1")
    parser.add_argument("--candidate-out", type=Path)
    parser.add_argument("--min-gain", type=float, default=0.0)
    parser.add_argument("--max-category-drop", type=float, default=0.0)
    parser.add_argument("--events-out", type=Path, help="Optional JSONL event stream for the Control Center")
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)

    emit_event(args.events_out, "benchmark_started", checkpoint=str(args.baseline))
    baseline_report = run_benchmark(args.baseline, args.benchmark)
    emit_event(args.events_out, "benchmark_completed", overall=baseline_report.get("overall"), languages=baseline_report.get("languages", {}))
    (args.work_dir / "baseline-report.json").write_text(
        json.dumps(baseline_report, ensure_ascii=False, indent=2), encoding="utf-8")
    weak_areas = analyze_errors(baseline_report)
    (args.work_dir / "error-analysis.json").write_text(
        json.dumps(weak_areas, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"weak_areas": weak_areas}, ensure_ascii=False, indent=2))

    if not args.approved_train_jsonl:
        if args.teacher_endpoint and args.teacher_model and os.getenv(args.teacher_api_key_env):
            emit_event(args.events_out, "teacher_request_started", model=args.teacher_model, weak_areas=[x["category"] for x in weak_areas])
            try:
                candidates = request_teacher_candidates(
                    args.teacher_endpoint, args.teacher_model, os.environ[args.teacher_api_key_env],
                    weak_areas, args.teacher_limit)
            except Exception as exc:
                emit_event(args.events_out, "teacher_request_failed", error_type=type(exc).__name__, message=str(exc))
                raise
            emit_event(args.events_out, "teacher_request_succeeded", candidates=len(candidates))
            queue_report = build_review_queue(candidates, args.work_dir / "teacher-review-queue.jsonl")
            print(json.dumps({"teacher_review_queue": queue_report}, ensure_ascii=False, indent=2))
        else:
            print("No teacher API configured. Set SUSU_TEACHER_BASE_URL, SUSU_TEACHER_MODEL and SUSU_TEACHER_API_KEY.")
        print("STOP: review candidates manually; only a separate approved dataset can enter SFT.")
        return

    if not args.approved_manifest or not args.validation_jsonl:
        parser.error("--approved-train-jsonl requires --approved-manifest and --validation-jsonl")
    manifest = validate_manifest(args.approved_train_jsonl, args.approved_manifest)
    if manifest.get("human_reviewed") is not True:
        parser.error("manifest must set human_reviewed=true")
    if args.approved_train_jsonl.resolve() == args.validation_jsonl.resolve() or args.validation_jsonl.resolve() == args.benchmark.resolve():
        parser.error("training, SFT validation, and benchmark files must be separate")
    candidate_path = args.candidate_out or args.work_dir / f"{args.version}.pt"
    import subprocess
    import sys
    subprocess.run([
        sys.executable, "-m", "susu_gpt_zero.sft",
        "--checkpoint", str(args.baseline),
        "--train-jsonl", str(args.approved_train_jsonl),
        "--validation-jsonl", str(args.validation_jsonl),
        "--manifest", str(args.approved_manifest),
        "--steps", str(args.train_steps),
        "--batch-size", str(args.batch_size),
        "--version", args.version,
        "--out", str(candidate_path),
    ], check=True)
    baseline_eval = run_benchmark(args.baseline, args.benchmark)
    candidate_eval = run_benchmark(candidate_path, args.benchmark)
    comparison = compare_and_promote(baseline_eval, candidate_eval,
                                     args.min_gain, args.max_category_drop)
    emit_event(args.events_out, "promotion_decision", **comparison)
    (args.work_dir / "promotion-report.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8")
    if comparison["promoted"]:
        write_active_version(args.work_dir / "active-version.json", candidate_path, comparison)
    print(json.dumps(comparison, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
