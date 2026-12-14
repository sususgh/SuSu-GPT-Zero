"""Isolated compiler/runner using disposable, network-disabled Docker containers.

Never executes generated source directly on the host. Docker must be installed and running.
Images should be pre-pulled and pinned by digest in production deployments.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

LANGUAGE_RUNNERS = {
    "python": ("python:3.12-slim", "main.py", ["python", "/workspace/main.py"]),
    "javascript": ("node:22-alpine", "main.js", ["node", "/workspace/main.js"]),
    "c": ("gcc:14", "main.c", ["sh", "-lc", "gcc -O2 -Wall -Wextra -o /tmp/program /workspace/main.c && /tmp/program"]),
    "cpp": ("gcc:14", "main.cpp", ["sh", "-lc", "g++ -std=c++20 -O2 -Wall -Wextra -o /tmp/program /workspace/main.cpp && /tmp/program"]),
    "java": ("eclipse-temurin:21", "Main.java", ["sh", "-lc", "javac -d /tmp /workspace/Main.java && java -cp /tmp Main"]),
    "go": ("golang:1.23-alpine", "main.go", ["sh", "-lc", "GOTOOLCHAIN=local GOPROXY=off go run /workspace/main.go"]),
    "rust": ("rust:1.83", "main.rs", ["sh", "-lc", "rustc /workspace/main.rs -o /tmp/program && /tmp/program"]),
}
MAX_SOURCE_BYTES = 128_000


def run_code(language: str, source: str, *, timeout_seconds: int = 8,
             input_text: str = "", docker_executable: str = "docker") -> dict:
    if language not in LANGUAGE_RUNNERS:
        raise ValueError(f"unsupported sandbox language: {language}")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("source must be non-empty text")
    if len(source.encode("utf-8")) > MAX_SOURCE_BYTES:
        raise ValueError("source exceeds maximum size")
    if not 1 <= timeout_seconds <= 30:
        raise ValueError("timeout_seconds must be between 1 and 30")
    if shutil.which(docker_executable) is None:
        return {"status": "unavailable", "reason": "docker_not_installed", "language": language}
    image, filename, command = LANGUAGE_RUNNERS[language]
    with tempfile.TemporaryDirectory(prefix="susu-code-lab-") as directory:
        root = Path(directory)
        (root / filename).write_text(source, encoding="utf-8")
        args = [
            docker_executable, "run", "--rm", "--network", "none",
            "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--pids-limit", "64", "--memory", "256m", "--cpus", "1",
            "--user", "65534:65534", "--tmpfs", "/tmp:rw,nosuid,size=64m",
            "--mount", f"type=bind,src={root},dst=/workspace,readonly",
            "--workdir", "/workspace", image, *command,
        ]
        try:
            completed = subprocess.run(args, input=input_text, capture_output=True, text=True,
                                       timeout=timeout_seconds, check=False)
            return {
                "status": "passed" if completed.returncode == 0 else "failed",
                "language": language, "returncode": completed.returncode,
                "stdout": completed.stdout[-8000:], "stderr": completed.stderr[-8000:],
                "timed_out": False, "sandbox": "docker-network-disabled",
            }
        except subprocess.TimeoutExpired as exc:
            return {"status": "timeout", "language": language, "timed_out": True,
                    "stdout": (exc.stdout or "")[-8000:] if isinstance(exc.stdout, str) else "",
                    "stderr": (exc.stderr or "")[-8000:] if isinstance(exc.stderr, str) else "",
                    "sandbox": "docker-network-disabled"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", required=True, choices=sorted(LANGUAGE_RUNNERS))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=8)
    args = parser.parse_args()
    result = run_code(args.language, args.source.read_text(encoding="utf-8"),
                      timeout_seconds=args.timeout)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["status"] == "passed" else 1)


if __name__ == "__main__":
    main()
