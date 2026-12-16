"""The Python examples in the README are complete programs, and print what it says."""

import re
import sys
from pathlib import Path

import pytest

from wmaudit.cli import main


def example(containing: str) -> str:
    readme = (Path(__file__).parent.parent / "README.md").read_text()
    return next(code for code in re.findall(r"```python\n(.*?)```", readme, re.S) if containing in code)


def test_the_benchmark_example_runs(tmp_path, monkeypatch, capsys):
    (tmp_path / "mine.py").write_text(example("class Point"))
    monkeypatch.chdir(tmp_path)
    main(["mine:Point"])
    report = capsys.readouterr().out
    assert "| Solved at the start | **flag** | 0.9% of tasks start at their goal. |" in report


def movable(tmp_path, monkeypatch, capsys, *options: str) -> str:
    """The report on the example that says how its world may be moved."""
    (tmp_path / "mine.py").write_text(example("class Point"))
    (tmp_path / "movable.py").write_text(example("class Movable(Point)"))
    monkeypatch.chdir(tmp_path)
    for name in ("mine", "movable"):  # Another test may have loaded them from its own folder.
        monkeypatch.delitem(sys.modules, name, raising=False)
    main(["movable:Movable", *options])
    return capsys.readouterr().out


def test_the_symmetry_example_runs(tmp_path, monkeypatch, capsys):
    report = movable(tmp_path, monkeypatch, capsys, "--runs", "2")
    assert "| Symmetry (state) | ok | Of " in report
    assert "| Lookup with moved pieces (state) | " in report


@pytest.mark.slow
def test_the_symmetry_example_gives_the_numbers_in_the_readme(tmp_path, monkeypatch, capsys):
    report = movable(tmp_path, monkeypatch, capsys)
    assert "Copying recorded actions solves 78.9% (state). Moving recorded pieces to where they are needed" in report
    assert " solves 84.3% (state). Memory alone can explain a score up to that." in report
    assert "a solution to 21.5% of tasks, and to at least 70.1% if a piece of it may be moved." in report


def test_the_model_example_runs(capsys):
    pytest.importorskip("cleanjepa")
    code = example("class MyModel")
    assert "range(1000, 21000, 1000)" in code
    exec(code.replace("range(1000, 21000, 1000)", "[1000]"), {"__name__": "example"})  # One run is enough here.
    printed = capsys.readouterr().out
    assert "lookup (pixels): 100.0%" in printed
    assert "my model: 0.0%" in printed
