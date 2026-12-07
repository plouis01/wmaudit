"""Benchmarks that can be audited by name: name -> function that builds the benchmark from a seed."""

from __future__ import annotations

import importlib
import sys
from collections.abc import Callable
from pathlib import Path

from wmaudit.benchmark import Benchmark


def find(name: str) -> dict[str, Callable[[int], Benchmark]]:
    """Look up a benchmark by name.

    Names are `locks`, and `module:function` for your own.
    """
    if name == "locks":
        from wmaudit.benchmarks.locks import Locks

        return {name: Locks}
    if ":" in name:
        module, function = name.split(":", 1)
        if (here := str(Path.cwd())) not in sys.path:
            sys.path.insert(0, here)  # An installed command does not look in the current folder by itself.
        return {name: getattr(importlib.import_module(module), function)}
    raise ValueError(f"unknown benchmark {name!r}: use locks or module:function")
