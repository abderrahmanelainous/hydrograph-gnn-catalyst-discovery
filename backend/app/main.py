import json
import os
from pathlib import Path
from typing import Annotated

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .predictor import (
    CatalystPredictor,
    read_atoms_from_upload,
    read_atoms_from_xyz_text,
)

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).parent / "data"
torch.set_num_threads(int(os.getenv("HG_THREADS", "2")))
app = FastAPI(title="HydroGraph", version="1.0")
predictor = CatalystPredictor(os.getenv("MODEL_PATH", ROOT / "model/hydrograph.pt"))
Text = Annotated[str, Field(max_length=524288)]


@app.get("/api/health")
def health():
    return {
        "ok": predictor.loaded,
        "device": str(predictor.device),
        "epoch": predictor.checkpoint_epoch,
    }


@app.get("/api/research")
def research():
    return {
        k: json.loads((DATA / (k + ".json")).read_text(encoding="utf8"))
        for k in ["training", "benchmark"]
    }


@app.get("/api/examples")
def examples():
    return {x.stem: x.read_text() for x in (DATA / "examples").glob("*.xyz")}


def build_adsorption_response(clean, reference, combined):
    from collections import Counter

    if Counter(clean["composition"]) + Counter(reference["composition"]) != Counter(
        combined["composition"]
    ):
        raise ValueError("Combined composition must equal surface plus adsorbate")
    if clean["pbc"] != combined["pbc"] or not np.allclose(
        clean["cell"], combined["cell"]
    ):
        raise ValueError("Surface and combined cells must match")
    return {
        "structures": [clean, reference, combined],
        "adsorption_energy_eV": None,
        "note": "V1 uses an OC20 reference convention. Subtracting the three outputs can double count references. No adsorption free energy or ranking is reported.",
    }


class XYZPayload(BaseModel):
    xyz_text: Text
    name: str = "pasted_structure.xyz"


class AdsorptionXYZPayload(BaseModel):
    clean_surface_xyz: Text
    adsorbate_xyz: Text
    adsorbed_surface_xyz: Text
    clean_surface_name: str = "clean_surface.xyz"
    adsorbate_name: str = "adsorbate.xyz"
    adsorbed_surface_name: str = "adsorbate_on_surface.xyz"


@app.post("/api/predict/upload")
async def predict_upload(file: UploadFile):
    try:
        file_bytes = await file.read(524289)
        atoms = read_atoms_from_upload(file_bytes, file.filename or "structure.xyz")
        return predictor.predict_atoms(
            atoms, sample_id=file.filename or "uploaded_structure"
        )
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
            if type(exc) is ValueError
            else "Cannot process this structure",
        ) from exc


@app.post("/api/predict/xyz")
def predict_xyz(payload: XYZPayload):
    try:
        atoms = read_atoms_from_xyz_text(payload.xyz_text)
        return predictor.predict_atoms(atoms, sample_id=payload.name)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
            if type(exc) is ValueError
            else "Cannot process this structure",
        ) from exc


@app.post("/api/adsorption/xyz")
def adsorption_xyz(payload: AdsorptionXYZPayload):
    try:
        clean_atoms = read_atoms_from_xyz_text(payload.clean_surface_xyz)
        adsorbate_atoms = read_atoms_from_xyz_text(payload.adsorbate_xyz)
        adsorbed_atoms = read_atoms_from_xyz_text(payload.adsorbed_surface_xyz)

        clean_result = predictor.predict_atoms(
            clean_atoms, sample_id=payload.clean_surface_name
        )
        adsorbate_result = predictor.predict_atoms(
            adsorbate_atoms, sample_id=payload.adsorbate_name
        )
        adsorbed_result = predictor.predict_atoms(
            adsorbed_atoms, sample_id=payload.adsorbed_surface_name
        )

        return build_adsorption_response(
            clean_result, adsorbate_result, adsorbed_result
        )
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
            if type(exc) is ValueError
            else "Cannot process this structure",
        ) from exc


@app.post("/api/adsorption/upload")
async def adsorption_upload(
    clean_surface: UploadFile,
    adsorbate: UploadFile,
    adsorbed_surface: UploadFile,
):
    try:
        clean_atoms = read_atoms_from_upload(
            await clean_surface.read(524289),
            clean_surface.filename or "clean_surface.xyz",
        )
        adsorbate_atoms = read_atoms_from_upload(
            await adsorbate.read(524289), adsorbate.filename or "adsorbate.xyz"
        )
        adsorbed_atoms = read_atoms_from_upload(
            await adsorbed_surface.read(524289),
            adsorbed_surface.filename or "adsorbate_on_surface.xyz",
        )

        clean_result = predictor.predict_atoms(
            clean_atoms, sample_id=clean_surface.filename or "clean_surface.xyz"
        )
        adsorbate_result = predictor.predict_atoms(
            adsorbate_atoms, sample_id=adsorbate.filename or "adsorbate.xyz"
        )
        adsorbed_result = predictor.predict_atoms(
            adsorbed_atoms,
            sample_id=adsorbed_surface.filename or "adsorbate_on_surface.xyz",
        )

        return build_adsorption_response(
            clean_result, adsorbate_result, adsorbed_result
        )
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
            if type(exc) is ValueError
            else "Cannot process this structure",
        ) from exc


if (ROOT / "frontend/dist").is_dir():
    app.mount("/", StaticFiles(directory=ROOT / "frontend/dist", html=True))
