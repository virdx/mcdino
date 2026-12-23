"""The quickstart notebook runs from its first to its last cell.

The cells with the tag ``setup`` (package install, Hugging Face login) are
not run. The backbone is the ``FakeDinoBackbone`` of ``conftest.py``.
"""

import json
from pathlib import Path

NOTEBOOK = Path(__file__).parents[1] / "examples" / "quickstart.ipynb"


def test_the_quickstart_notebook_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # the notebook writes its checkpoints to runs/
    cells = json.loads(NOTEBOOK.read_text())["cells"]
    code = [
        "".join(cell["source"])
        for cell in cells
        if cell["cell_type"] == "code"
        and "setup" not in cell["metadata"].get("tags", [])
    ]
    assert len(code) >= 5
    scope: dict = {"__name__": "__main__"}
    exec("\n\n".join(code), scope)

    assert scope["logits"].shape == (len(scope["test_set"]), scope["CHANNELS"])
    assert "test/cls/accuracy" in scope["metrics"]
    assert (tmp_path / "runs" / "quickstart" / "best.ckpt").is_file()
