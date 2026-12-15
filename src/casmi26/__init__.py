"""CASMI 2026 molecule-identification workspace."""

from __future__ import annotations

from typing import Any

__version__ = "0.1.0"

_CLASS3_EXPORTS = frozenset({
    "CandidateRecord",
    "Class3BenchmarkEvaluator",
    "Class3CandidateGenerator",
    "Class3Query",
    "ScaffoldSplit",
})

__all__ = sorted(_CLASS3_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _CLASS3_EXPORTS:
        from casmi26 import class3_harness

        return getattr(class3_harness, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
