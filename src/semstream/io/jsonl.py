"""Atomic UTF-8 JSONL reader, writer, and line-by-line appender."""

from __future__ import annotations

import dataclasses
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable


def _to_json_line(row: Any) -> str:
    if dataclasses.is_dataclass(row) and not isinstance(row, type):
        payload = dataclasses.asdict(row)
    else:
        payload = row
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def write_jsonl_atomic(path: Path, rows: Iterable[Any]) -> None:
    """Atomically write `rows` as UTF-8 JSONL using a same-directory temp file + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(_to_json_line(row))
                handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def append_jsonl(path: Path, row: Any) -> None:
    """Append a single JSONL line safely and flush to disk."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(_to_json_line(row))
        handle.write("\n")
        handle.flush()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a UTF-8 JSONL file, skipping blank lines."""
    target = Path(path)
    rows: list[dict[str, Any]] = []
    with target.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows
