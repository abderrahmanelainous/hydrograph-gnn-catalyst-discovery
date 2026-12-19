import json
import sys
from pathlib import Path

import pytest
import torch
from ase.io import write

from backend.app.periodic import PeriodicGNN, graph
from scripts.benchmark import fixtures, main


def test_experiment(tmp_path, monkeypatch):
    train, test = fixtures(42)
    for name, rows in [("train", train), ("test", test)]:
        atoms = [a for a, _, _ in rows[:2]]
        for a in atoms:
            a.info.clear()
        write(tmp_path / (name + ".xyz"), atoms, format="extxyz")
    cfg = tmp_path / "test.yaml"
    cfg.write_text(
        Path("configs/improved.yaml").read_text().replace("epochs: 24", "epochs: 1")
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bench",
            "--config",
            str(cfg),
            "--train",
            str(tmp_path / "train.xyz"),
            "--test",
            str(tmp_path / "test.xyz"),
            "--split",
            "id",
            "--output",
            str(tmp_path),
        ],
    )
    main()
    d = json.loads((tmp_path / "results.json").read_text(encoding="utf8"))
    assert len(d["models"]) == 4
    for name in ["v2", "schnet"]:
        obj = torch.load(
            tmp_path / (name + ".pt"), map_location="cpu", weights_only=True
        )
        m = PeriodicGNN(name, **obj["config"]["model"])
        m.load_state_dict(obj["model"])
        y, _ = m.eval()(graph(test[0][0], m.cutoff))
        assert y.item() + obj["offset"] == pytest.approx(
            d["models"][name]["predictions"][0]["predicted"], abs=1e-5
        )


def test_notebooks():
    for path in Path("notebooks").glob("*.ipynb"):
        for cell in json.loads(path.read_text())["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), str(path), "exec")
