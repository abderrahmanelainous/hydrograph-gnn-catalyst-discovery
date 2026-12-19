# Local verification record

## Passed

- 24 Python tests on CPU covering the original checkpoint regression, file inputs, invalid structures, reference consistency, symmetry, periodic wrapping, finite differences, training, checkpoint reloads, metric arithmetic and notebook syntax.
- The original and converted checkpoints both produced −0.6769655346870422 eV for the in-memory Cu18H example. The regression test also compares all 57 force components after EXTXYZ serialization.
- Ruff lint and formatting checks, production frontend build, Docker Compose CPU build, container dependency check and API health check.
- Chrome end-to-end test at 1440 × 950 and 390 × 844. The test exercises navigation, controls, atom selection, force arrows, paste and file inputs, rejection of invalid XYZ, triple inputs, JSON download, history and page-width overflow. See [desktop](overview.png) and [mobile](mobile.png).
- Two seeded CPU runs reproduced energy MAE, energy RMSE, energy MAE per atom, force MAE, force RMSE, mean cosine and bootstrap endpoints for each method. Timing is machine-dependent. All three MLflow records contained a matching JSON artifact.
- Structure and evaluation notebook cells executed locally. V1 training cells passed syntax checks. The external EXTXYZ evaluation path was exercised with test fixtures.
- GPU Compose configuration parsed successfully.

## Open validation work

GPU execution and full OC20 retraining were not run. See the [hosted checks](https://github.com/abderrahmanelainous/hydrograph-gnn-catalyst-discovery/actions) for the current CI status. The original validation LMDB and out-of-distribution datasets were absent. Reconstruct the exact reference and free-atom conventions before comparing with published results. Checkpoint metadata alone cannot confirm those conventions for each training frame.

The app is a local research demo. Use trusted structure files. See the [data attribution](../README.md#data-attribution) for the dataset source and transformations.
