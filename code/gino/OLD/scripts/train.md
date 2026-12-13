# Midterm GINO trainer

`train.py` is the course submission's baseline trainer. It uses a tighter 32³ Cartesian grid, an upstream GINO graph encoder and decoder, and the full training geometry pool per epoch. Evaluation uses raw pressure on the entire validation and test meshes. The packaged code's `N_TRAIN_POINTS` caps subsampling during training at 10,000 vertices for larger meshes. The archived baseline logs do not record this setting or the trainer digest.

Run the baseline commands in the [training guide](../../../../TRAINING.md). The script uses CUDA and the PyTorch-compatible `torch-scatter` extension. Its output paths are relative to the current working directory, so the guide runs it from a dedicated results folder.
