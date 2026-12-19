# HydroGraph model card

## OC20 V1 · served model

A PyTorch model maps atomic numbers and Cartesian positions to one scalar energy and three force components per atom. Its 1,150,466 parameters include 192-dimensional embeddings, 48 radial basis functions, five residual message-passing layers, an energy readout and a directional force head. The radius graph uses a 7 Å cutoff and direct distances. It omits periodic images. The force head is independent of the energy gradient.

The original notebook requests referenced energy during preprocessing. See the [OC20 preparation guide](https://github.com/facebookresearch/fairchem/blob/main/docs/catalysts/datasets/oc20.md). The original LMDB was unavailable for a row-level provenance audit. Treat the scalar as an OC20 model output. Do not subtract a bare slab and an isolated hydrogen atom from it or infer hydrogen adsorption free energy. There is no experimentally validated activity threshold here.

### Evidence and data boundaries

The saved checkpoint reports 200,000 training frames, 20,000 val_id frames, seed 42, batch size 8 and 15 epochs. Epoch 15 minimizes the recorded validation energy MAE. The historical notebook accumulates absolute component errors across all force entries, with no free-atom mask. This prevents a direct comparison with metrics that use only unconstrained atoms.

| Measure | Saved validation result |
| --- | ---: |
| Energy MAE per structure | 1.335899 eV |
| Force component MAE | 0.028577 eV/Å |

These are model-selection results. The repository contains [epoch histories, checkpoint fingerprints and ten rounded example predictions](backend/app/data/training.json). The complete set of validation predictions is unavailable. No new OC20 RMSE, prediction intervals, unseen-adsorbate results or unseen-catalyst scores are claimed.

![Recorded validation curves](reports/evaluation.png)

The original notebook also saved [energy parity](reports/parity.png), [signed residuals](reports/residuals.png), [absolute errors](reports/absolute.png) and [force parity](reports/force-parity.png) for visualization subsets. These are preserved images from the original run.

### Intended use

Use the demonstration to inspect graph construction, visualize predictions and discuss failure modes. The application checks composition, finite inputs, atom overlap, supported atomic numbers and matching cells. It flags atom counts outside 15–222, the observed range in a notebook sample of 3,000 training frames. This heuristic cannot certify chemical coverage. A valid element index does not establish that the element was learned well.

Use independent reference calculations before making scientific decisions. Do not use the model for molecular dynamics, reaction rates or material selection. The 3 Å links in the viewer illustrate nearby atoms. Model edges use a 7 Å cutoff. The visible unit cell is for context. Displayed distances are direct Cartesian distances. Arrows are normalized to the largest force in the current structure.

## Experimental periodic models

[Periodic V2 and the SchNet-style comparator](backend/app/periodic.py) use ASE neighbor lists with cell offsets, a 4.5 Å smooth cutoff and negative energy gradients for forces. V2 concatenates source features and radial inputs. The comparator multiplies projected source features by learned distance filters. It is a compact implementation inspired by continuous-filter convolutions, not a reproduction of a published SchNet result.

The [configuration](configs/improved.yaml) specifies width 32, two blocks, 24 basis functions, AdamW, 24 epochs, a learning rate of 0.002 and force weight 0.3. The training objective combines squared structure energy error with mean squared force component error. The two networks share a fixed split of perturbed Cu/H slabs generated with ASE EMT. Slab size and adsorption site repeat across the split. This is a software experiment with a narrow distribution. There are no DFT labels in this experiment.

The [raw benchmark](backend/app/data/benchmark.json) includes per-structure predictions, component errors, runtime, loss curves and structure-level bootstrap intervals. The intervals quantify variation in mean error for this small sample, not uncertainty on individual predictions. Average cosine ignores zero vectors. V2's negative mean cosine is a warning against using its vectors for relaxation.

## Provenance

Author · Abderrahman ELAINOUS. The original V1 training workflow and weights were recovered from the author's project files. The revised application, experiments and tests were developed with coding assistance. The deployment file contains model weights and scalar metadata only. Its SHA-256 must match the packaged manifest. No OC20 raw dataset is redistributed.


### Reading the archived plots

The poster used up to 300 validation batches, with up to 100,000 components sampled for the force scatter. Its energy MAE of 1.3152 eV therefore describes a different subset. Large target forces often correspond to predictions clustered near zero. A zero-force comparator on the same OC20 frames would help quantify how much V1 learned beyond this tendency. Those frames are unavailable here.
