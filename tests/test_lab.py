import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.io import read, write
from fastapi.testclient import TestClient

from backend.app.main import app, examples, predictor
from backend.app.periodic import PeriodicGNN, graph
from backend.app.predictor import CatalystPredictor
from scripts.benchmark import metrics

api = TestClient(app)
sample = read("examples/copper-h.xyz")


def infer(a):
    r = predictor.predict_atoms(a, "test")
    return r["energy_eV"], np.array(
        [[x[k] for k in ("fx", "fy", "fz")] for x in r["atoms"]]
    )


def test_original():
    y, f = infer(sample)
    np.testing.assert_allclose(
        [y, *f.flatten()],
        json.loads(Path("tests/original.json").read_text()),
        atol=2e-5,
    )


def test_health():
    assert api.get("/api/health").json()["epoch"] == 15
    assert len(api.get("/api/examples").json()) == 3
    d = api.get("/api/research").json()
    assert d["training"]["history"]["val_energy_mae"][-1] == pytest.approx(1.335899)
    assert d["benchmark"]["test"] == 12


def test_manifest(tmp_path):
    p = tmp_path / "fake.pt"
    p.write_bytes(b"junk")
    with pytest.raises(ValueError, match="manifest"):
        CatalystPredictor(p)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "0\n",
        "1\nx\nH nan 0 0",
        "2\nx\nH 0 0 0\nH 0 0 0",
        "1\nx\nX 0 0 0",
        "257\nx",
        "2\nx\nCu 0 0 0",
    ],
)
def test_invalid(text):
    assert api.post("/api/predict/xyz", json={"xyz_text": text}).status_code == 400


@pytest.mark.parametrize("fmt", ["xyz", "extxyz", "traj", "cif"])
def test_file(fmt):
    b = io.BytesIO() if fmt in ["traj", "cif"] else io.StringIO()
    write(b, sample, format=fmt)
    r = api.post("/api/predict/upload", files={"file": ("a." + fmt, b.getvalue())})
    assert r.status_code == 200, r.text
    assert r.json()["natoms"] == 19


def test_limit():
    assert (
        api.post(
            "/api/predict/upload", files={"file": ("x.xyz", b"x" * 524289)}
        ).status_code
        == 400
    )


def test_review():
    d = examples()
    names = dict(
        clean_surface=d["surface"],
        adsorbate=d["hydrogen"],
        adsorbed_surface=d["copper-h"],
    )
    r = api.post(
        "/api/adsorption/upload", files={k: ("a.xyz", v) for k, v in names.items()}
    )
    assert r.json()["adsorption_energy_eV"] is None
    names["adsorbate"] = d["surface"]
    assert (
        api.post(
            "/api/adsorption/xyz", json={k + "_xyz": v for k, v in names.items()}
        ).status_code
        == 400
    )


def test_v1_symmetry():
    e, f = infer(sample)
    a = sample[::-1]
    a.rotate(90, "z")
    a.translate([1, 2, -2])
    ep, fp = infer(a)
    assert ep == pytest.approx(e, abs=2e-5)
    np.testing.assert_allclose(
        fp, f[::-1] @ np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]]), atol=2e-5
    )


@pytest.mark.parametrize("style", ["schnet", "v2"])
def test_periodic_symmetry(style):
    torch.manual_seed(7)
    model = PeriodicGNN(style).eval()

    def run(a):
        e, f = model(graph(a, model.cutoff))
        return e.item(), f.detach().numpy()

    a = sample.copy()
    e, f = run(a)
    a.positions[0] += a.cell[0]
    ep, fp = run(a)
    assert ep == pytest.approx(e, abs=1e-5)
    np.testing.assert_allclose(fp, f, atol=1e-5)
    np.testing.assert_allclose(fp.sum(0), 0, atol=1e-5)
    a.rotate(90, "z", rotate_cell=True)
    er, fr = run(a)
    assert er == pytest.approx(e, abs=1e-5)
    np.testing.assert_allclose(fr[:, 0], -f[:, 1], atol=2e-5)
    a = sample.copy()
    a.positions[-1, 2] += 0.005
    plus = run(a)[0]
    a.positions[-1, 2] -= 0.01
    assert -(plus - run(a)[0]) / 0.01 == pytest.approx(f[-1, 2], abs=0.0005)
    assert not run(Atoms("H"))[1].any()


def test_metrics():
    f = np.array([[1.0, 0, 0]])
    r = metrics([(1.0, 3.0, f, -f, 2.0)], 42)
    assert r["cosine"] == -1
    assert r["ci95"] == [2.0, 2.0]
    assert r["force_mae"] == pytest.approx(2 / 3)


def test_domain_flag():
    r = api.post("/api/predict/xyz", json={"xyz_text": examples()["hydrogen"]})
    assert any("15–222" in w for w in r.json()["warnings"])


def test_mismatched_cell():
    d = examples()
    r = api.post(
        "/api/adsorption/xyz",
        json={
            "clean_surface_xyz": d["surface"].replace("7.657966", "6.657966"),
            "adsorbate_xyz": d["hydrogen"],
            "adsorbed_surface_xyz": d["copper-h"],
        },
    )
    assert r.status_code == 400 and "cells" in r.json()["detail"]
