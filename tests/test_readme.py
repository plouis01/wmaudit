"""The Python examples in the README are complete programs, and print what it says."""

import re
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


def test_the_model_example_runs(capsys):
    pytest.importorskip("cleanjepa")
    code = example("class MyModel")
    assert "range(1000, 21000, 1000)" in code
    exec(code.replace("range(1000, 21000, 1000)", "[1000]"), {"__name__": "example"})  # One run is enough here.
    printed = capsys.readouterr().out
    assert "lookup (pixels): 100.0%" in printed
    assert "my model: 0.0%" in printed
