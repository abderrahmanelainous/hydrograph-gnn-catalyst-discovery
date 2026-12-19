# HydroGraph

[![HydroGraph checks](https://github.com/abderrahmanelainous/hydrograph-gnn-catalyst-discovery/actions/workflows/verify.yml/badge.svg)](https://github.com/abderrahmanelainous/hydrograph-gnn-catalyst-discovery/actions/workflows/verify.yml)

**What can a graph neural network tell us about hydrogen on a catalyst surface?**

Rotate a copper slab, select two atoms, inspect a force vector and trace the prediction back to the training run. HydroGraph pairs a trained OC20 model with a separate experiment on periodic message passing.

[Run locally](#run-locally) · [Model card](model_card.md) · [Training notebook](notebooks/02_oc20_training.ipynb) · [Verification](reports/verification.md)

![HydroGraph showing a copper surface with one hydrogen atom](reports/overview.png)

## Run locally

From the extracted project directory, start Docker Desktop and run the following command.

~~~sh
docker compose up --build -d
~~~

Open [HydroGraph](http://127.0.0.1:8087) or [the API explorer](http://127.0.0.1:8017/docs). The first build downloads dependencies. The V1 checkpoint is included. No cloud account, API token or dataset download is needed for inference. Stop the two services with `docker compose down`.

### A two-minute walkthrough

1. In **Structure explorer**, rotate the example and select two atoms to measure their separation. Switch on **Forces** and **Cell**. The arrows show direction and relative magnitude.
2. Choose **Run prediction**. The example has 18 copper atoms and one hydrogen atom. The reference CPU prediction is approximately −0.6770 eV. Export the atom-level JSON.
3. In **Screening**, check the three sample structures. The app verifies composition and cell consistency. It deliberately withholds a binding score because the training workflow requests referenced energies.
4. Open **Evaluation** to inspect the training curves. Compare the validation error with individual residuals. In **Benchmarks**, compare energy and force performance separately.
5. Reopen the previous result in **History**. Up to 25 runs are retained in this browser. The **Architecture** page explains the two different force prediction methods.

## What the measurements show

| V1 training record | Value |
| --- | ---: |
| OC20 training frames | 200,000 |
| Validation frames from val_id | 20,000 |
| Selected epoch | 15 |
| Energy MAE | 1.335899 eV |
| Force component MAE | 0.028577 eV/Å |

These are historical validation results. The [force parity plot](reports/force-parity.png) shows that large force components are often underestimated. V1 is a teaching and inspection tool. The model card explains its limits.

### Separate experiment on periodic graphs

The local experiment trains two small networks on the same 48 copper–hydrogen geometries and evaluates 12 held-out structures using ASE EMT labels. The mean baseline predicts the training-set mean energy and zero forces.

| Method | Energy MAE (eV) | Force MAE (eV/Å) | Mean force cosine |
| --- | ---: | ---: | ---: |
| Mean baseline | 0.7360 | 0.4979 | Undefined |
| SchNet-style filter | **0.4829** | 0.4456 | 0.1064 |
| Periodic V2 | 0.4933 | **0.3565** | −0.1341 |

The two error measures favor different models. V2's negative cosine also warns that its force directions are unreliable. The samples share surface motifs, and the energy error intervals overlap. These results cannot establish superiority on OC20.

![Held-out energy predictions, force errors and latency by structure size](reports/benchmark.png)

## Reproduce the experiments

Use Python 3.12 in an isolated environment with the CPU dependencies below. Node 22 is needed only when building the web client outside Docker.

~~~sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m scripts.benchmark
python -m scripts.figures
~~~

The benchmark writes weights and metrics to `runs/`. It uses [the V2 configuration](configs/improved.yaml). The figure script plots the committed [benchmark snapshot](backend/app/data/benchmark.json). To record new MLflow experiments, install `mlflow` and run `python -m scripts.benchmark --mlflow` with a local tracking store.

For an external comparison, supply two small disjoint EXTXYZ files with compatible OC20-referenced energies and forces. The split label is supplied by the researcher. The code cannot verify provenance. It loads these files into memory and fits the two experimental models from scratch. The V1 checkpoint has a separate training history.

~~~sh
python -m scripts.benchmark --train train.xyz --test heldout.xyz --split ood_cat --output runs/ood_cat
~~~

Available labels are `id`, `ood_ads`, `ood_cat` and `ood_both`. The original [training notebook](notebooks/02_oc20_training.ipynb) covers the large LMDB workflow. Start with [structure inspection](notebooks/01_structure.ipynb) and [evaluation](notebooks/03_evaluation.ipynb) for lightweight exercises.

### Development and browser tests

With the Docker app running, use the following commands to test the UI.

~~~sh
cd frontend
npm ci
npm run build
npx playwright install chromium
npm test
~~~

For a single-process local server after building the client, stop Docker Compose and run `python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8087` from the project root. For hot reload, run the API on port 8017 and use `npm run dev` inside the frontend directory.

## Repository guide

| Path | Purpose |
| --- | --- |
| [backend/app](backend/app) | FastAPI, checkpoint validation, V1 inference and periodic models |
| [frontend/src](frontend/src) | React workspace and 3D coordinates projected using Three.js |
| [examples](examples) | Copper slab, hydrogen reference and combined example |
| [configs](configs) | Historical V1 settings and runnable V2 configuration |
| [scripts](scripts) | Training comparison, metrics, optional tracking and figures |
| [tests](tests) | Numerical, integration and data-contract checks |

**Abderrahman ELAINOUS** · Scientific machine learning · [Open Catalyst 2020](https://github.com/facebookresearch/fairchem/blob/main/docs/catalysts/datasets/oc20.md)

## Data attribution

The V1 model was trained on [Open Catalyst 2020](https://github.com/facebookresearch/fairchem/blob/main/docs/catalysts/datasets/oc20.md) by Chanussot et al., distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The project uses a subset of structures, constructs radius graphs, normalizes energy targets and reports derived predictions and metrics. The separate Cu/H benchmark uses generated structures and the ASE EMT calculator.

This dataset license applies to the source data. The deployment checkpoint is a converted version of the author's trained V1 model.
