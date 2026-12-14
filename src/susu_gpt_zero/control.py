"""File-based cooperative controls and append-only JSONL event stream."""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path


def emit_event(event_path: Path | None, event: str, **fields) -> None:
    if event_path is None:
        return
    event_path.parent.mkdir(parents=True, exist_ok=True)
    record = {"timestamp": datetime.now(timezone.utc).isoformat(), "event": event, **fields}
    with event_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def wait_if_paused(control_path: Path | None, event_path: Path | None = None) -> bool:
    """Return False when a stop request is received; pause is cooperative between steps."""
    if control_path is None:
        return True
    announced = False
    while control_path.exists():
        try:
            state = json.loads(control_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            state = {"command": "run"}
        command = state.get("command", "run")
        if command == "stop":
            emit_event(event_path, "training_stop_requested")
            return False
        if command != "pause":
            if announced:
                emit_event(event_path, "training_resumed")
            return True
        if not announced:
            emit_event(event_path, "training_paused")
            announced = True
        time.sleep(0.5)
    return True


def write_control(path: Path, command: str) -> None:
    if command not in {"run", "pause", "stop"}:
        raise ValueError("command must be run, pause or stop")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps({"command": command, "updated_at": datetime.now(timezone.utc).isoformat()}),
                         encoding="utf-8")
    os.replace(temporary, path)
