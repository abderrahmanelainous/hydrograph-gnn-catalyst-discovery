import hashlib
import io
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import ase.io
import numpy as np
import torch
from ase import Atoms
from ase.data import chemical_symbols

from .model_def import SimpleOC20GNN


@dataclass
class GraphData:
    z: torch.Tensor
    pos: torch.Tensor
    y: torch.Tensor
    sample_id: str
    cell: torch.Tensor | None = None
    tags: torch.Tensor | None = None

    @property
    def natoms(self):
        return int(self.z.numel())


def collate_graphs(samples):
    z_list, pos_list, y_list, batch_list = [], [], [], []
    ids, natoms = [], []

    for graph_idx, data in enumerate(samples):
        n = data.natoms
        natoms.append(n)
        z_list.append(data.z)
        pos_list.append(data.pos)
        y_list.append(data.y.reshape(1))
        batch_list.append(torch.full((n,), graph_idx, dtype=torch.long))
        ids.append(data.sample_id)

    return {
        "z": torch.cat(z_list).long(),
        "pos": torch.cat(pos_list).float(),
        "y": torch.cat(y_list).float(),
        "batch": torch.cat(batch_list).long(),
        "natoms": torch.tensor(natoms, dtype=torch.long),
        "ids": ids,
    }


def move_batch_to_device(batch, device):
    return {
        k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
        for k, v in batch.items()
    }


def atoms_to_graphdata(atoms: Atoms, sample_id: str):
    return GraphData(
        z=torch.as_tensor(atoms.numbers, dtype=torch.long),
        pos=torch.as_tensor(atoms.positions, dtype=torch.float32),
        y=torch.tensor(0.0, dtype=torch.float32),
        tags=torch.as_tensor(atoms.get_tags(), dtype=torch.long),
        cell=torch.as_tensor(atoms.cell.array, dtype=torch.float32),
        sample_id=sample_id,
    )


def _safe_float(value):
    if value is None:
        return None
    value = float(value)
    if math.isnan(value) or math.isinf(value):
        return None
    return value


class CatalystPredictor:
    def __init__(self, model_path: str | Path, device: str | None = None):
        self.model_path = Path(model_path)
        self.device = self._choose_device(device)
        self.model: SimpleOC20GNN | None = None
        self.training_config: dict[str, Any] = {}
        self.model_config: dict[str, Any] = {}
        self.energy_mean = 0.0
        self.energy_std = 1.0
        self.best_val_energy_mae = None
        self.checkpoint_epoch = None

        if self.model_path.exists():
            self.load()

    def _choose_device(self, requested):
        if requested:
            if requested == "cuda" and not torch.cuda.is_available():
                return torch.device("cpu")
            return torch.device(requested)
        env_device = os.getenv("DEVICE", "").strip().lower()
        if env_device:
            if env_device == "cuda" and not torch.cuda.is_available():
                return torch.device("cpu")
            return torch.device(env_device)
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @property
    def loaded(self):
        return self.model is not None

    def load(self):
        expected = json.loads(
            (Path(__file__).parent / "data/training.json").read_text()
        )["sha256"]
        if hashlib.sha256(self.model_path.read_bytes()).hexdigest() != expected:
            raise ValueError("Checkpoint does not match the V1 manifest")
        checkpoint = torch.load(
            self.model_path, map_location=self.device, weights_only=True
        )

        self.training_config = checkpoint.get("training_config", {})
        self.model_config = checkpoint.get("model_config") or self.training_config.get(
            "model_config", {}
        )

        if not self.model_config:
            raise ValueError(
                "Checkpoint does not contain model_config. Save the model using the "
                "notebook checkpoint code before using this demo."
            )

        self.energy_mean = float(
            checkpoint.get("energy_mean", self.training_config.get("energy_mean", 0.0))
        )
        self.energy_std = float(
            checkpoint.get("energy_std", self.training_config.get("energy_std", 1.0))
        )

        self.best_val_energy_mae = checkpoint.get("best_val_energy_mae")
        self.checkpoint_epoch = checkpoint.get("epoch")

        model = SimpleOC20GNN(**self.model_config).to(self.device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        self.model = model

    def denormalize_energy(self, value):
        return value * self.energy_std + self.energy_mean

    def predict_atoms(self, atoms: Atoms, sample_id: str):
        if self.model is None:
            raise RuntimeError(
                f"Model is not loaded. Put your checkpoint at {self.model_path} "
                "or set MODEL_PATH."
            )

        if (
            not 1 <= len(atoms) <= 256
            or not np.isfinite(atoms.positions).all()
            or not np.isfinite(atoms.cell.array).all()
            or abs(atoms.positions).max() > 1e5
        ):
            raise ValueError("Expected 1–256 atoms with finite, bounded coordinates")
        if min(atoms.numbers) < 1 or max(atoms.numbers) > self.model.max_z:
            raise ValueError("Unsupported atomic number")
        from scipy.spatial.distance import pdist

        if (pdist(atoms.positions) < 0.1).any():
            raise ValueError("Atoms overlap")
        data = atoms_to_graphdata(atoms, sample_id=sample_id)
        batch = move_batch_to_device(collate_graphs([data]), self.device)

        with torch.no_grad():
            outputs = self.model(batch)

        if "energy_norm" in outputs:
            energy_tensor = self.denormalize_energy(outputs["energy_norm"])
        else:
            energy_tensor = outputs["energy"]

        predicted_energy = float(energy_tensor[0].detach().cpu())

        forces = None
        if "forces" in outputs:
            forces = outputs["forces"].detach().cpu().numpy()

        if not np.isfinite(predicted_energy) or not np.isfinite(forces).all():
            raise ValueError("Prediction is not finite")
        return self._format_result(atoms, data, predicted_energy, forces)

    def _format_result(self, atoms, data, predicted_energy, forces):
        numbers = atoms.numbers.tolist()
        positions = np.asarray(atoms.positions, dtype=float)
        elements = [chemical_symbols[int(z)] for z in numbers]
        composition = {}
        for element in elements:
            composition[element] = composition.get(element, 0) + 1

        atoms_out = []
        for i, (z, element, pos) in enumerate(zip(numbers, elements, positions)):
            row = {
                "index": i,
                "element": element,
                "atomic_number": int(z),
                "x": _safe_float(pos[0]),
                "y": _safe_float(pos[1]),
                "coord_z": _safe_float(pos[2]),
            }
            if forces is not None:
                row.update(
                    {
                        "fx": _safe_float(forces[i, 0]),
                        "fy": _safe_float(forces[i, 1]),
                        "fz": _safe_float(forces[i, 2]),
                    }
                )
            atoms_out.append(row)

        force_summary = None
        if forces is not None:
            force_mag = np.linalg.norm(forces, axis=1)
            force_summary = {
                "mean_eV_A": _safe_float(force_mag.mean()),
                "max_eV_A": _safe_float(force_mag.max()),
                "component_mae_reference": None,
            }

        return {
            "id": data.sample_id,
            "energy_eV": _safe_float(predicted_energy),
            "natoms": data.natoms,
            "elements": sorted(composition.keys()),
            "composition": composition,
            "cell": np.asarray(atoms.cell.array, dtype=float).tolist(),
            "pbc": [bool(v) for v in atoms.pbc.tolist()],
            "force_summary": force_summary,
            "atoms": atoms_out,
            "model": {
                "device": str(self.device),
                "checkpoint": self.model_path.name,
                "checkpoint_epoch": self.checkpoint_epoch,
                "best_val_energy_mae": self.best_val_energy_mae,
                "energy_mean": self.energy_mean,
                "energy_std": self.energy_std,
            },
            "warnings": (
                ["Periodic images are ignored by V1."] if atoms.pbc.any() else []
            )
            + (
                [
                    "Atom count falls outside the observed range of 15–222 in a 3,000-frame training sample."
                ]
                if not 15 <= len(atoms) <= 222
                else []
            ),
            "note": "OC20 model output. No calibrated uncertainty or catalyst ranking.",
        }


def read_atoms_from_upload(file_bytes: bytes, filename: str):
    if len(file_bytes) > 524288:
        raise ValueError("Maximum file size is 512 KiB")
    suffix = Path(filename).suffix.lower()
    if suffix in {".xyz", ".extxyz"}:
        return read_atoms_from_xyz_text(file_bytes.decode("utf-8-sig"))
    if suffix not in {".traj", ".cif"}:
        raise ValueError("Use XYZ, EXTXYZ, CIF or TRAJ")
    return ase.io.read(io.BytesIO(file_bytes), format=suffix[1:], index=0)


def read_atoms_from_xyz_text(xyz_text: str):
    text = xyz_text.strip()
    lines = text.splitlines()
    if (
        not lines
        or not lines[0].strip().isdigit()
        or not 1 <= int(lines[0]) <= 256
        or len(lines) != int(lines[0]) + 2
    ):
        raise ValueError("Supply one XYZ frame with atom count and a comment line")
    return ase.io.read(io.StringIO(text + "\n"), format="extxyz", index=0)
