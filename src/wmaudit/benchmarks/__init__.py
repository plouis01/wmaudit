"""Benchmarks that can be audited by name: name -> function that builds the benchmark from a seed."""

from __future__ import annotations

import importlib
import re
import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path

from wmaudit.benchmark import Benchmark

GRID9 = ("l0", "l1", "l2", "l3", "l4", "l5")


def find(name: str) -> dict[str, Callable[[int], Benchmark]]:
    """Look up a benchmark by name.

    Names are `tworoom`, `tworoom-50-100` (goals 50 steps ahead, a budget of 100 steps; any numbers will do), `grid9-l0`
    to `grid9-l5`, `grid9` for all six, `locks`, and `module:function` for your own.
    """
    if name == "locks":
        from wmaudit.benchmarks.locks import Locks

        return {name: Locks}
    if re.fullmatch(r"tworoom(-\d+-\d+)?", name):
        from wmaudit.benchmarks.tworoom import TwoRoom

        return {name: partial(TwoRoom, **dict(zip(("offset", "budget"), map(int, name.split("-")[1:]))))}
    levels = GRID9 if name == "grid9" else [lv for lv in GRID9 if name == f"grid9-{lv}"]
    if levels:
        try:
            from wmaudit.benchmarks.grid9 import Grid9
        except ImportError as error:
            install = 'pip install "wmaudit[grid9] @ git+https://github.com/plouis01/wmaudit"'
            raise ImportError(f"{error}. Grid9 needs CleanJepa: {install}") from error

        return {f"grid9-{level}": partial(Grid9, level) for level in levels}
    if ":" in name:
        module, function = name.split(":", 1)
        if (here := str(Path.cwd())) not in sys.path:
            sys.path.insert(0, here)  # An installed command does not look in the current folder by itself.
        return {name: getattr(importlib.import_module(module), function)}
    raise ValueError(f"unknown benchmark {name!r}: use tworoom, grid9, grid9-l0 to grid9-l5, locks or module:function")
