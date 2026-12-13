# MyGINOProject

**Aerodynamic surface pressure with a geometry-informed neural operator**

> **Course project disclosure.** Sahaj Jain developed this work as the final project for *Deep Learning for Physical Systems* at Johns Hopkins University. This repository is the portfolio edition of that submission.

**38–40% lower mean pressure error than my midterm GINO rerun** on two held-out benchmarks. My final model (Experiment 10) reached **7.09% on 111 ShapeNet Cars** and **6.33% on 50 Ahmed bodies**, using 150 training geometries per epoch. The surrogate maps a vehicle surface mesh and inlet speed to pressure at each surface vertex, which can be integrated to estimate aerodynamic force and moment.

![Mean held-out pressure error for the midterm rerun and Experiment 10 on ShapeNet Cars and Ahmed Body](figures/held-out-pressure.png)

## What I changed

I designed, ran and analyzed the experiments and wrote the project trainer around the [GINO method](https://papers.neurips.cc/paper_files/paper/2023/hash/70518ea42831f02afc3a2828993935ad-Abstract-Conference.html) and [NeuralOperator library](https://github.com/neuraloperator/neuraloperator).

1. **Geometry to grid.** A signed-distance field encodes the mesh on a tight Cartesian box. I allocate grid points along axes with larger exterior SDF gradients and fold the ShapeNet queries into a half-domain using spanwise symmetry. A speed-conditioned Tucker-factorized Fourier operator captures global interactions on the grid.
2. **Grid to surface.** Fluid-side weighted least squares transfers all 64 latent channels to irregular mesh vertices. Fitting local polynomials at the surface avoids mixing in solid-side grid values. An MLP combines the interpolated features with coordinates, normals and curvature to predict a normalized pressure coefficient. At inference I undo the normalization and multiply by the dataset convention $q = U_\infty^2/2$ to recover raw pressure.
3. **Physics and training.** The loss combines pressure error with integrated force and moment errors and soft latent boundary penalties. Gradient-norm balancing scales the auxiliary terms. I used clustering and residual-based sampling to rotate 150 geometries per epoch, and on Ahmed bodies I sampled pressure vertices and load quadrature independently.

## Held-out benchmark

| Dataset | Train pool / val / test | Midterm GINO rerun | Final model (Exp. 10) |
| --- | ---: | ---: | ---: |
| ShapeNet Cars | 450 / 50 / 111 | 11.48% | **7.09%** |
| Ahmed Body | 408 / 50 / 50 | 10.59% | **6.33%** |

Each score averages the per-geometry relative L2 error on raw pressure over **all** vertices of each test mesh. Experiment 10 lowered the baseline by 4.39 and 4.26 percentage points, respectively. It uses RBF kernel PCA and case-only Optuna tuning. It recorded **2.85% mean force error** and **3.74% mean moment error** on Ahmed. These are single-run comparisons against the full-pool midterm rerun. [Run settings, provenance and limitations](benchmark/README.md)

## Run locally

With Python 3.10+, run these commands from the repo root. The demo reconstructs an analytic pressure field on a synthetic sphere and checks that fluid-side weighted least squares exactly reproduces an affine field. It runs on CPU without data, a trained model or a GPU.

~~~bash
python -m pip install -r requirements.txt
python demo/wls_surface.py
~~~

## Train and evaluate on GPU

Both [the midterm GINO trainer](code/gino/OLD/scripts/train.py) and [the final Experiment 10 trainer](final_final/train.py) are included. From the repo root on Linux or WSL2 with an NVIDIA GPU:

~~~bash
conda env create -f environment.yml
conda activate aerodynamic-pressure
hf auth login
hf download SahajJain/gino-data car.pkl ahmed.pkl --repo-type dataset --local-dir inputs/data
python demo/load_benchmark.py inputs/data/car.pkl
python demo/load_benchmark.py inputs/data/ahmed.pkl
~~~

The Hugging Face dataset is access-controlled. Sign in with an authorized account. The loader checks the exact input hashes. [Dataset access and loading](demo/load_benchmark.md)

Run Experiment 10 with `GINO_CASE=1 python -B -u final_final/train.py`. Case `1` is ShapeNet Cars and case `2` is Ahmed Body. The [training guide](TRAINING.md) includes the baseline commands, output locations and the difference between the submitted trainer and the archived benchmark run.
