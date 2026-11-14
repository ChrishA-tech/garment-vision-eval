import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from gve import config as C


@pytest.fixture
def small_classes(monkeypatch):
    monkeypatch.setattr(C, "MIN_CLASS_COUNT", {"articleType": 20, "baseColour": 20, "usage": 20})
    return C


@pytest.fixture
def tmp_project(monkeypatch, tmp_path, small_classes):
    for name in ("DATA_DIR", "RESULTS", "MODELS"):
        monkeypatch.setattr(C, name, tmp_path / name.lower())
    monkeypatch.setattr(C, "ROOT", tmp_path)
    (tmp_path / "README.md").write_text("# x\n<!-- RESULTS:START -->\nold\n<!-- RESULTS:END -->\n")
    return tmp_path
