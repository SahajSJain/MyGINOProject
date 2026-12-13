# Reproduce the training workflow

Use Linux or WSL2 with Conda and an NVIDIA GPU visible to PyTorch. The archived runs used a single NVIDIA A100 on Rockfish. The first run builds SDF caches and, for Experiment 10, WLS stencils. Allow disk space for inputs, caches and model checkpoints.

## 1. Create the training environment

Run from the repository root.

~~~bash
conda env create -f environment.yml
conda activate aerodynamic-pressure
python -c "import open3d, optuna, pyvista, sklearn, torch, torch_scatter; from neuralop.models import GINO; from neuralop.layers.fno_block import FNOBlocks; assert torch.cuda.is_available(), 'CUDA GPU not available'; print(torch.__version__, torch.cuda.get_device_name(0))"
~~~

The environment follows the Canvas package's Python 3.11 and CUDA 12.6 dependencies. `torch-scatter` must match the PyTorch CUDA build. [PyTorch CUDA wheels](https://download.pytorch.org/whl/cu126/torch/) · [PyG installation notes](https://pytorch-geometric.readthedocs.io/en/stable/notes/installation.html)

## 2. Download the data

Use an account with access to the prepared Hugging Face dataset. The command downloads both files. To run just one benchmark, name only its pickle.

~~~bash
hf auth login
hf download SahajJain/gino-data car.pkl ahmed.pkl --repo-type dataset --local-dir inputs/data
python demo/load_benchmark.py inputs/data/car.pkl
python demo/load_benchmark.py inputs/data/ahmed.pkl
~~~

The staged ShapeNet reference JSON provides the Fourier-mode counts, original dataset digest and the reference case-selection history checked by the final trainer. Keep it at its packaged path. [Inspect the downloaded data](demo/load_benchmark.md)

## 3. Choose and run a trainer

Case `1` is ShapeNet Cars. Case `2` is Ahmed Body. The two model runs are independent.

**Final model (Experiment 10)**

~~~bash
GINO_CASE=1 python -B -u final_final/train.py
GINO_CASE=2 python -B -u final_final/train.py
~~~

Outputs go to `results/final_final/shapenet/` or `results/final_final/ahmed/`, including convergence and test CSVs, weights and VTK samples. Repeating the same command resumes from its rolling checkpoint when present. [Final trainer notes](final_final/train.md)

**Midterm GINO baseline**

~~~bash
mkdir -p results/midterm_run
(
  cd results/midterm_run
  GINO_CASE=1 python -B -u ../../code/gino/OLD/scripts/train.py
  GINO_CASE=2 python -B -u ../../code/gino/OLD/scripts/train.py
)
~~~

The subshell keeps the working directory at the repo root afterward. The midterm trainer writes case-specific checkpoints, loss files, plots and sample surfaces to `results/midterm_run/`. A repeat launch starts a new run and can overwrite outputs for that case. [Midterm trainer notes](code/gino/OLD/scripts/train.md)

## Reproduction scope

Both Python trainers match the submitted Canvas package byte for byte. The benchmark aggregates come from the archived A100 runs. The submitted Experiment 10 script is a simplified port of the original research trainer. It passed a small synthetic parity check documented with the submission, while full-dataset parity is unverified. The baseline run did not record a trainer digest. This repo provides training and evaluation from scratch once the inputs are accessible. [Benchmark provenance](benchmark/README.md)
