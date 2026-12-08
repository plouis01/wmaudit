"""Benchmarks that can be audited by name: name -> function that builds the benchmark from a seed."""

from __future__ import annotations

import importlib
import re
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from pathlib import Path

from wmaudit.benchmark import Benchmark

GRID9 = ("l0", "l1", "l2", "l3", "l4", "l5")
NAMES = "tworoom, cube, grid9, grid9-l0 to grid9-l5, locks or module:function"


def find(name: str) -> dict[str, Callable[[int], Benchmark]]:
    """Look up a benchmark by name.

    Names are `tworoom` and `cube`, `tworoom-50-100` and `cube-50-100` (goals 50 steps ahead, a budget of 100 steps; any
    numbers will do), `grid9-l0` to `grid9-l5`, `grid9` for all six, `locks`, and `module:function` for your own.
    """
    if name == "locks":
        from wmaudit.benchmarks.locks import Locks

        return {name: Locks}
    if re.fullmatch(r"(tworoom|cube)(-\d+-\d+)?", name):
        world, *numbers = name.split("-")
        if world == "tworoom":
            from wmaudit.benchmarks.tworoom import TwoRoom as World
        else:
            with packages("cube"):
                from wmaudit.benchmarks.cube import Cube as World

        return {name: partial(World, **dict(zip(("offset", "budget"), map(int, numbers))))}
    levels = GRID9 if name == "grid9" else [lv for lv in GRID9 if name == f"grid9-{lv}"]
    if levels:
        with packages("grid9"):
            from wmaudit.benchmarks.grid9 import Grid9

        return {f"grid9-{level}": partial(Grid9, level) for level in levels}
    if ":" in name:
        module, function = name.split(":", 1)
        if (here := str(Path.cwd())) not in sys.path:
            sys.path.insert(0, here)  # An installed command does not look in the current folder by itself.
        return {name: getattr(importlib.import_module(module), function)}
    raise ValueError(f"unknown benchmark {name!r}: use {NAMES}")


@contextmanager
def packages(extra: str) -> Iterator[None]:
    """If an import in here fails, say how to install what the benchmark needs."""
    try:
        yield
    except ImportError as error:
        install = f'pip install "wmaudit[{extra}] @ git+https://github.com/plouis01/wmaudit"'
        raise ImportError(f"{error}. This benchmark needs more packages: {install}") from error
