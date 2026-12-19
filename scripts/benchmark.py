"""Run from the project root with python -m scripts.benchmark."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from ase.build import add_adsorbate, fcc111
from ase.calculators.emt import EMT
from ase.io import read

from backend.app.periodic import PeriodicGNN, graph
from backend.app.predictor import CatalystPredictor


def fixtures(seed):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(60):
        a = fcc111("Cu", (2, 2, 2 + i % 2), vacuum=7)
        add_adsorbate(a, "H", rng.uniform(1.25, 2.3), ["ontop", "bridge", "fcc"][i % 3])
        a.positions += rng.normal(0, 0.025, a.positions.shape)
        a.calc = EMT()
        rows.append((a, a.get_potential_energy(), a.get_forces()))
    return rows[:48], rows[48:]


def load(path):
    return [
        (a, a.get_potential_energy(), a.get_forces(apply_constraint=False))
        for a in read(path, index=":")
    ]


def metrics(records, seed):
    e = np.array([p - y for y, p, *_ in records])
    f = np.concatenate([r[2] for r in records])
    pred = np.concatenate([r[3] for r in records])
    delta = pred - f
    norm = np.linalg.norm(f, axis=1) * np.linalg.norm(pred, axis=1)
    ok = norm > 1e-10
    cos = (pred * f).sum(axis=1)[ok] / norm[ok]
    rng = np.random.default_rng(seed)
    boot = [rng.choice(abs(e), len(e)).mean() for _ in range(1000)]
    return {
        "n": len(e),
        "energy_mae": abs(e).mean(),
        "energy_rmse": np.sqrt(np.mean(e**2)),
        "energy_mae_atom": np.mean(abs(e) / [len(r[2]) for r in records]),
        "force_mae": abs(delta).mean(),
        "force_rmse": np.sqrt(np.mean(delta**2)),
        "cosine": float(cos.mean()) if len(cos) else None,
        "ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
        "median_ms": float(np.median([r[4] for r in records])),
        "predictions": [
            {
                "actual": float(y),
                "predicted": float(p),
                "atoms": len(f),
                "force_mae": float(abs(f - pf).mean()),
                "ms": t,
            }
            for y, p, f, pf, t in records
        ],
    }


def bench(rows, fn, seed):
    fn(rows[0][0])
    results = []
    for a, y, f in rows:
        start = time.perf_counter()
        p, pf = fn(a)
        results.append((y, p, f, pf, (time.perf_counter() - start) * 1000))
    return metrics(results, seed)


def fit(style, train, test, cfg, device, out):
    seed = cfg["seed"]
    torch.manual_seed(seed)
    m = PeriodicGNN(style, **cfg["model"]).to(device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    opt = torch.optim.AdamW(m.parameters(), lr=cfg["learning_rate"])
    center = float(np.mean([y for _, y, _ in train]))
    samples = [
        (
            graph(a, m.cutoff, device),
            float(y - center),
            torch.tensor(f, dtype=torch.float32, device=device),
        )
        for a, y, f in train
    ]
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    losses = []
    for _ in range(cfg["epochs"]):
        total = 0
        for k in rng.permutation(len(samples)):
            g, y, f = samples[k]
            opt.zero_grad()
            e, forces = m(g)
            loss = (e - y) ** 2 + cfg["force_weight"] * ((forces - f) ** 2).mean()
            loss.backward()
            opt.step()
            total += loss.item()
        losses.append(total / len(samples))
    elapsed = time.perf_counter() - start
    m.eval()

    def infer(a):
        e, f = m(graph(a, m.cutoff, device))
        return e.item() + center, f.detach().cpu().numpy()

    result = bench(test, infer, seed)
    result.update(
        training_seconds=elapsed,
        loss=losses,
        parameters=sum(p.numel() for p in m.parameters()),
        gpu_peak_mb=torch.cuda.max_memory_allocated() / 1e6
        if device == "cuda"
        else None,
    )
    torch.save(
        {"model": m.state_dict(), "offset": center, "style": style, "config": cfg},
        out / (style + ".pt"),
    )
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/improved.yaml")
    p.add_argument("--train")
    p.add_argument("--test")
    p.add_argument("--split", choices=["id", "ood_ads", "ood_cat", "ood_both"])
    p.add_argument("--device", default="cpu", choices=["cuda", "cpu"])
    p.add_argument("--mlflow", action="store_true")
    p.add_argument("--output", type=Path, default=Path("runs"))
    args = p.parse_args()
    if any([args.train, args.test, args.split]) and not all(
        [args.train, args.test, args.split]
    ):
        p.error("supply train, test and split together")
    cfg = yaml.safe_load(Path(args.config).read_text())
    torch.set_num_threads(2)
    seed = cfg["seed"]
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    if args.train and Path(args.train).resolve() == Path(args.test).resolve():
        p.error("select disjoint files")
    train, test = (load(args.train), load(args.test)) if args.train else fixtures(seed)
    base = float(np.mean([y for _, y, _ in train]))
    models = {"Mean": bench(test, lambda a: (base, np.zeros_like(a.positions)), seed)}
    if args.train:
        v1 = CatalystPredictor("model/hydrograph.pt", args.device)

        def original(a):
            r = v1.predict_atoms(a, "test")
            return r["energy_eV"], np.array(
                [[v[k] for k in ("fx", "fy", "fz")] for v in r["atoms"]]
            )

        models["V1 pretrained"] = bench(test, original, seed)
    for name in ["schnet", "v2"]:
        models[name] = fit(name, train, test, cfg, args.device, out)
    doc = {
        "dataset": args.split or "ASE EMT · Cu/H",
        "device": args.device,
        "train": len(train),
        "test": len(test),
        "config": cfg,
        "models": models,
    }
    (out / "results.json").write_text(
        json.dumps(doc, indent=2, allow_nan=False), encoding="utf8"
    )
    for name, r in models.items():
        print(name, r["energy_mae"], r["force_mae"])
        if args.mlflow:
            import mlflow

            with mlflow.start_run(run_name=name):
                mlflow.log_params(
                    {
                        "dataset": doc["dataset"],
                        "seed": seed,
                        "device": args.device,
                        "train": len(train),
                        **cfg["model"],
                    }
                )
                mlflow.log_metrics(
                    {k: v for k, v in r.items() if isinstance(v, (int, float))}
                )
                mlflow.log_artifact(str(out / "results.json"))


if __name__ == "__main__":
    main()
