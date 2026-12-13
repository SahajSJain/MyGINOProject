# Benchmark protocol and provenance

For each test mesh, compute 100 times the Euclidean norm of the prediction error divided by the Euclidean norm of its reference raw surface pressure. Compute this on all mesh vertices, then take the arithmetic mean across geometries. Force and moment errors use the equivalent relative L2 on the integrated three-component vectors. All results use the validation-best model.

| Dataset | Experiment 10 grid | Fourier modes | Training geometries / epoch | Unique training geometries seen |
| --- | --- | --- | ---: | ---: |
| ShapeNet Cars | 32 × 64 × 128, half box | 12 × 24 × 48 | 150 | 449 |
| Ahmed Body | 128 × 32 × 64, full box | 48 × 12 × 24 | 150 | 408 |

- **Midterm GINO rerun.** A 32³ tight box with GINO graph encoder and decoder, using the full training pools of 450 and 408. The raw-pressure test scores come from the final losses and agree with the rounded terminal logs. The archive has no baseline per-test-geometry table or recorded baseline trainer digest, so the baseline mean and complete case membership could not be independently reconstructed from baseline predictions. The logs identify the same input files by hash prefix, and the baseline code reads the embedded splits.
- **Experiment 10.** The submitted final model. Uses 99%-energy RBF Kernel PCA (120 retained components on ShapeNet, 29 on Ahmed), K-means, 15-epoch case refresh and case-only Optuna tuning. Trainer SHA-256 `1aa140d737efeb72a9dd2d44c2621f4d409e9e36436507cde11a2df5abc46c32`.
- **Verification.** The Experiment 10 means, p95, force and moment aggregates in [the CSV](held-out.csv) were recomputed from the original per-geometry metric tables and checked against the archived summaries. Experiment 10 uses one run per dataset (seed 0). The comparison with the midterm combines changes in architecture and training.

Li et al. report 7.12% for the ShapeNet decoder-only variant (Table 2), 8.31% for Ahmed decoder-only on a 64³ grid (Table 3) and 7.87% for the separate Ahmed 80³ grid ablation (Table 4). They used 500 train and 111 held-out geometries for ShapeNet and 500 train and 51 held-out for Ahmed. Our headline uses the local midterm rerun to compare runs on the course project's split. [GINO paper](https://papers.neurips.cc/paper_files/paper/2023/hash/70518ea42831f02afc3a2828993935ad-Paper-Conference.pdf#page=7)

The project adaptation credits Li et al. for GINO, NeuralOperator for the upstream implementation, and course work and Wu et al. for the residual-adaptive sampling ideas. ShapeNet Cars follows the car-pressure dataset described by Umetani and Bickel. Ahmed Body uses simulation data distributed by the NVIDIA PhysicsNeMo team. [Umetani and Bickel](https://research-explorer.ista.ac.at/record/4) · [Wu et al.](https://arxiv.org/abs/2207.10289)
