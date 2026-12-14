"""Native SuSu GPT checkpoint adapter for coding-plan and repair generation.

This adapter loads the repository's own TinyGPT weights. It deliberately has
no teacher-API fallback: weak or malformed generations fail visibly instead
of silently delegating code writing to another model.
"""
from __future__ import annotations

import re
from pathlib import Path

import torch

from .model import TinyGPT
from .tokenizer import tokenizer_from_dict

SUPPORTED_LANGUAGES = {
    "python", "javascript", "c", "cpp", "java", "go", "rust",
}


class NativeCodingError(RuntimeError):
    """The native checkpoint could not produce a usable coding response."""


class NativeCodingBrain:
    def __init__(self, checkpoint: Path, *, max_new_tokens: int = 384) -> None:
        if not 16 <= max_new_tokens <= 2048:
            raise ValueError("max_new_tokens must be between 16 and 2048")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict) or not {"config", "tokenizer", "model_state"} <= payload.keys():
            raise ValueError("checkpoint is missing config, tokenizer, or model_state")
        self.tokenizer = tokenizer_from_dict(payload["tokenizer"])
        self.model = TinyGPT(**payload["config"])
        self.model.load_state_dict(payload["model_state"])
        self.model.eval()
        self.max_new_tokens = max_new_tokens
        self.checkpoint = str(checkpoint)
        self.model_version = str(payload.get("version", "unknown"))

    def _generate(self, prompt: str) -> str:
        try:
            token_ids = self.tokenizer.encode(prompt)
        except ValueError as exc:
            raise NativeCodingError(
                "The checkpoint tokenizer does not contain every character in the coding prompt. "
                "Train/retrain with the coding prompt templates and target languages in the corpus."
            ) from exc
        if not token_ids:
            raise NativeCodingError("The native coding prompt encoded to zero tokens")
        if len(token_ids) > self.model.block_size:
            raise NativeCodingError(
                f"Coding prompt uses {len(token_ids)} tokens but checkpoint context is "
                f"{self.model.block_size}; retrain with a larger --block-size and matching tokenizer."
            )

        tokens = torch.tensor([token_ids], dtype=torch.long)
        generated: list[int] = []
        with torch.no_grad():
            for _ in range(self.max_new_tokens):
                context = tokens[:, -self.model.block_size:]
                logits, _ = self.model(context)
                next_id = int(torch.argmax(logits[0, -1, :]).item())
                generated.append(next_id)
                tokens = torch.cat((tokens, torch.tensor([[next_id]], dtype=torch.long)), dim=1)
        return self.tokenizer.decode(generated)

    @staticmethod
    def _parse_response(text: str, required_language: str | None = None) -> tuple[str, str]:
        language_match = re.search(r"(?im)^\s*LANGUAGE\s*:\s*([a-zA-Z0-9_+#.-]+)\s*$", text)
        source_match = re.search(r"(?im)^\s*SOURCE\s*:\s*\n", text)
        if not language_match or not source_match:
            raise NativeCodingError(
                "Native model output did not follow the required LANGUAGE: ... / SOURCE: ... format"
            )
        language = language_match.group(1).lower()
        aliases = {"c++": "cpp", "js": "javascript", "py": "python"}
        language = aliases.get(language, language)
        if language not in SUPPORTED_LANGUAGES:
            raise NativeCodingError(f"Native model selected unsupported compiler language: {language}")
        if required_language and language != required_language:
            raise NativeCodingError(
                f"Native model selected {language}, but task requires {required_language}"
            )
        source = text[source_match.end():]
        source = re.split(r"(?im)^\s*<END>\s*$", source, maxsplit=1)[0].strip()
        source = re.sub(r"^\s*```[a-zA-Z0-9_+-]*\s*\n", "", source)
        source = re.sub(r"\n```\s*$", "", source).strip()
        if not source:
            raise NativeCodingError("Native model returned an empty source block")
        return language, source

    def plan(self, task) -> tuple[str, str]:
        language_rule = (
            f"Required language: {task.language}."
            if task.language else
            "Choose exactly one language from Python, JavaScript, C, C++, Java, Go, Rust."
        )
        prompt = (
            "You are SuSu GPT, a programming model. Solve the task yourself.\n"
            f"{language_rule}\n"
            f"Task: {task.description}\n"
            f"Expected standard output: {task.acceptance_stdout!r}\n"
            "Return exactly this format, with no explanation before it:\n"
            "LANGUAGE: python\nSOURCE:\n"
            "complete source code\n<END>\n"
        )
        return self._parse_response(self._generate(prompt), task.language)

    def repair(self, task, source: str, execution: dict, attempt: int) -> tuple[str, str]:
        language = task.language
        if language is None:
            # The first planner's language is retained by the agent in the repair task copy.
            language = getattr(task, "_selected_language", None)
        if language not in SUPPORTED_LANGUAGES:
            raise NativeCodingError("Repair requires the language selected by the native planner")
        prompt = (
            "You are SuSu GPT repairing your own program. Diagnose the compiler/runtime output "
            "and return a complete corrected program, not a patch.\n"
            f"Task: {task.description}\nLanguage: {language}\n"
            f"Expected stdout: {task.acceptance_stdout!r}\n"
            f"Repair attempt: {attempt}\n"
            f"Previous source:\n{source}\n"
            f"Execution status: {execution.get('status')}\n"
            f"Exit code: {execution.get('returncode')}\n"
            f"Compiler/runtime stdout:\n{execution.get('stdout', '')}\n"
            f"Compiler/runtime stderr:\n{execution.get('stderr', '')}\n"
            "Return exactly this format:\n"
            f"LANGUAGE: {language}\nSOURCE:\n"
            "complete corrected source code\n<END>\n"
        )
        _, repaired = self._parse_response(self._generate(prompt), language)
        diagnosis = (
            f"Native SuSu GPT generated repair attempt {attempt} using its own checkpoint "
            f"(version {self.model_version}); the sandbox will verify it."
        )
        return repaired, diagnosis
