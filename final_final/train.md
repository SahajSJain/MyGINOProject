# Experiment 10 trainer

`train.py` is the standalone final trainer from the course submission. It builds an SDF grid and fluid-side WLS stencils, trains a speed-conditioned Tucker TFNO and surface MLP, and evaluates surface pressure and integrated loads on the held-out geometries.

Run the commands in the [training guide](../TRAINING.md). This script uses 150 geometries per epoch, a 15-epoch case refresh and case-only Optuna tuning every 30 epochs starting at epoch 31. ShapeNet uses a half box with reflected surface queries. Ahmed Body uses full-box stencils, vertex residual sampling and independent area-weighted load integration.

The packaged script has SHA-256 `81bfe062383de80fb0ac422ee526bbd26211b27d0a3915914c9118e5f0f90cc2`. Published portfolio scores refer to the original Rockfish run listed in the [benchmark audit](../benchmark/README.md). The packaged port was compared on synthetic inputs. Full-dataset numerical parity remains unverified.
