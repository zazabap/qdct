"""The modules depend on each other in one direction only, and the old names the paper uses still work."""
import ast
import importlib
from pathlib import Path

import pytest

import qdct

ROOT = Path(qdct.__file__).parent
MAY_IMPORT = {"tt": {"tt"}, "circuits": {"tt", "circuits"}, "builders": {"tt", "circuits", "builders"},
              "transforms": {"tt", "builders"}}
OLD_NAMES = {"core": "circuits.reference", "dst_circuit": "circuits.dst_circuit", "flag_cell": "circuits.flag_cell"}


def parts_imported(path):
    """The subpackages and modules of qdct that a file imports, also inside functions."""
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"relative import in {path}"
            names = [f"{node.module}.{alias.name}" for alias in node.names]
        elif isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        else:
            continue
        yield from (name.split(".")[1] for name in names if name.startswith("qdct."))


@pytest.mark.parametrize("part", MAY_IMPORT)
def test_one_way_dependencies(part):
    files = sorted((ROOT / part).glob("*.py")) or [ROOT / f"{part}.py"]
    for path in files:
        assert set(parts_imported(path)) <= MAY_IMPORT[part], path


def test_nothing_else_at_the_top_level():
    assert {p.stem for p in ROOT.glob("*.py")} == {"__init__", "transforms", *OLD_NAMES}


@pytest.mark.parametrize("old, new", OLD_NAMES.items())
def test_old_names(old, new):
    old, new = (importlib.import_module(f"qdct.{name}") for name in (old, new))
    assert old.__all__ and all(getattr(old, name) is getattr(new, name) for name in old.__all__)
