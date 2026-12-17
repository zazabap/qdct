"""The scripts in examples/ run and give the right result."""
import runpy
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[1] / "examples"


def test_heat_2d():
    assert runpy.run_path(str(FOLDER / "heat_2d.py"))["main"](n=12) < 1e-10
