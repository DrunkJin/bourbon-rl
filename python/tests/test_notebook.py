"""The code of the Colab notebook must run, here with little training."""
import json
import sys
from pathlib import Path

import bourbon  # noqa: F401


def test_colab_notebook(tmp_path, monkeypatch):
    book = json.loads((Path(__file__).parents[2] / "examples" / "colab.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in book["cells"] if c["cell_type"] == "code"]
    assert cells[0] == "!pip install -q bourbon-rl"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys.modules["bourbon.show"], "open_page", lambda url: None)
    scope = {}
    for c in cells[1:]:
        exec(c.replace("iterations=60", "iterations=2"), scope)
    assert (tmp_path / "jump.onnx").exists()
