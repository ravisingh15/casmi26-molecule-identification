"""Helpers for the derived Kaggle notebooks.

Several kernels in this workspace wrap a complete frozen notebook as base64 in
a small outer notebook. The builder patches one or two frozen cells, re-encodes
the payload and updates the pinned hash. These helpers keep that logic in one
place and verify every layer before writing an artifact.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

FROZEN_CELL = 4
HASH_PATTERN = re.compile(r"FROZEN_SHA256='([0-9a-f]{64})'")
B64_PATTERN = re.compile(r"FROZEN_B64='([^']+)'")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256(path.read_bytes())


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise ValueError(f"{label}: expected one occurrence, found {count}")
    return text.replace(old, new, 1)


@dataclass
class FrozenEnvelope:
    outer: dict
    frozen: dict
    wrapper: str
    old_sha: str
    old_b64: str


def load_frozen(notebook: Path, cell_index: int = FROZEN_CELL) -> FrozenEnvelope:
    outer = json.loads(notebook.read_text())
    wrapper = outer["cells"][cell_index]["source"]
    if not isinstance(wrapper, str):
        raise TypeError(f"{notebook.name}: wrapper cell {cell_index} must be a string")
    sha_match = HASH_PATTERN.search(wrapper)
    b64_match = B64_PATTERN.search(wrapper)
    if not sha_match or not b64_match:
        raise ValueError(f"{notebook.name}: frozen payload markers not found")
    old_sha, old_b64 = sha_match.group(1), b64_match.group(1)
    frozen_bytes = base64.b64decode(old_b64)
    if sha256(frozen_bytes) != old_sha:
        raise ValueError(f"{notebook.name}: frozen payload hash mismatch")
    return FrozenEnvelope(outer, json.loads(frozen_bytes), wrapper, old_sha, old_b64)


def reencode(outer: dict, frozen: dict, wrapper: str, old_sha: str, old_b64: str,
             cell_index: int = FROZEN_CELL) -> str:
    payload = json.dumps(frozen, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    new_sha = sha256(payload)
    new_b64 = base64.b64encode(payload).decode("ascii")
    wrapper = replace_once(
        wrapper, f"FROZEN_SHA256='{old_sha}'", f"FROZEN_SHA256='{new_sha}'", "FROZEN_SHA256"
    )
    wrapper = replace_once(
        wrapper, f"FROZEN_B64='{old_b64}'", f"FROZEN_B64='{new_b64}'", "FROZEN_B64"
    )
    outer["cells"][cell_index]["source"] = wrapper
    return new_sha


def decode_written(notebook: Path) -> tuple[dict, dict, str]:
    """Return (outer, frozen, frozen_sha) after checking a written artifact."""
    outer = json.loads(notebook.read_text())
    wrapper = outer["cells"][FROZEN_CELL]["source"]
    sha_match = HASH_PATTERN.search(wrapper)
    b64_match = B64_PATTERN.search(wrapper)
    if not sha_match or not b64_match:
        raise ValueError(f"{notebook.name}: written frozen payload markers not found")
    frozen_bytes = base64.b64decode(b64_match.group(1))
    frozen_sha = sha_match.group(1)
    if sha256(frozen_bytes) != frozen_sha:
        raise ValueError(f"{notebook.name}: written frozen payload hash mismatch")
    return outer, json.loads(frozen_bytes), frozen_sha


def compile_notebook(notebook: dict, label: str = "notebook") -> None:
    for index, cell in enumerate(notebook["cells"]):
        if cell.get("cell_type") != "code":
            continue
        source = cell.get("source", "")
        if isinstance(source, list):
            source = "".join(source)
        compile(source, f"{label}_cell_{index}", "exec")


def write_notebook(outer: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(outer, ensure_ascii=False, indent=1) + "\n")


def write_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")
