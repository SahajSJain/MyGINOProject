# MyGINOProject

**Aerodynamic surface pressure with a geometry-informed neural operator**

> **Course project disclosure.** Sahaj Jain developed this work as the final project for *Deep Learning for Physical Systems* at Johns Hopkins University. This repository is the portfolio edition of that submission.

**38–40% lower mean pressure error than my midterm GINO rerun** on two held-out benchmarks. My final model (Experiment 10) reached **7.09% on 111 ShapeNet Cars** and **6.33% on 50 Ahmed bodies**, using 150 training geometries per epoch. The surrogate maps a vehicle surface mesh and inlet speed to pressure at each surface vertex, which can be integrated to estimate aerodynamic force and moment.

![Mean held-out pressure error for the midterm rerun and Experiment 10 on ShapeNet Cars and Ahmed Body](figures/held-out-pressure.png)

## Training-case selection with SVD + K-means

The main training change was **which 150 geometries the model sees each epoch**. The original SVD + K-means approach compresses the training geometries' signed-distance fields into low-dimensional coordinates, clusters the coordinates, and chooses the geometry nearest each centroid. This adapts what Nayak and Goswami call a “PCA combined with KMeans trajectory selection strategy” to vehicle geometry. [Nayak and Goswami](https://arxiv.org/abs/2509.06154)

**Experiment 10** keeps K-means and uses **RBF kernel PCA** for the embedding, retaining 120 components for ShapeNet Cars and 29 for Ahmed Body. It uses 150 clusters to choose the initial representatives and a separate 50-cluster fit to score how representative each case is. Every 15 epochs it refreshes the subset by blending that score with the model's pressure-error rank. Optuna tunes the blend every 30 epochs. [Final trainer](final_final/train.py)

## Architecture

![Course-report architecture figure showing the midterm GINO, the final TFNO and surface decoder, and the fluid-side weighted least-squares stencil](figures/gino-architecture.png)

*Figure 5 from the course report. The final model uses four Tucker-factorized Fourier blocks, fluid-side interpolation and a surface MLP with direct geometry features.*

I designed, ran and analyzed the experiments and wrote the project trainer around the [GINO method](https://papers.neurips.cc/paper_files/paper/2023/hash/70518ea42831f02afc3a2828993935ad-Abstract-Conference.html) and [NeuralOperator library](https://github.com/neuraloperator/neuraloperator).

1. **Geometry to grid.** A signed-distance field encodes the mesh on a tight Cartesian box. I allocate grid points along axes with larger exterior SDF gradients and fold the ShapeNet queries into a half-domain using spanwise symmetry. A speed-conditioned Tucker-factorized Fourier operator captures global interactions on the grid.
2. **Grid to surface.** Fluid-side weighted least squares transfers all 64 latent channels to irregular mesh vertices. Fitting local polynomials at the surface avoids mixing in solid-side grid values. An MLP combines the interpolated features with coordinates, normals and curvature to predict a normalized pressure coefficient. At inference I undo the normalization and multiply by the dataset convention $q = U_\infty^2/2$ to recover raw pressure.
3. **Physics and training.** The loss combines pressure error with integrated force and moment errors and soft latent boundary penalties. Gradient-norm balancing scales the auxiliary terms. On Ahmed Body, the trainer samples pressure vertices and load quadrature independently.

## Held-out benchmark

| Dataset | Our train / val / test | Our midterm | Our Experiment 10 | Li et al. (2023) |
| --- | ---: | ---: | ---: | --- |
| ShapeNet Cars | 450 / 50 / 111 | 11.48% | **7.09%** | 7.12% decoder-only |
| Ahmed Body | 408 / 50 / 50 | 10.59% | **6.33%** | 8.31% decoder-only (64³) / 7.87% (80³) |

Our score averages per-geometry relative L2 error on raw pressure across all vertices. Experiment 10 also recorded **2.85% mean force error** and **3.74% mean moment error** on Ahmed Body. [Run settings and provenance](benchmark/README.md)

Li et al. used 500 training geometries on each dataset, with 111 held-out ShapeNet cars and 51 held-out Ahmed bodies. The published results are reference values from a different training protocol, with a different Ahmed split. [Li et al., Tables 2–4](https://papers.nips.cc/paper_files/paper/2023/file/70518ea42831f02afc3a2828993935ad-Paper-Conference.pdf#page=7)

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

## Use of AI tools

A large language model (Claude, Anthropic) was used as an assistant in this work. It wrote the scripts that convert the raw ShapeNet car and Ahmed body datasets into the files used for training, and the function that computes the signed distance function with Open3D. For the training script, which was written by the author, it explained the GINO architecture and the neuraloperator library, suggested code snippets and helped identify and fix errors. In the report, it was used to draft and edit parts of the text and to correct grammar. For the work after the midterm, Claude also drew the architecture diagrams of Figure 5 in TikZ, which the author reviewed and approved, and wrote the ParaView script that renders the surface-pressure figures of Section 8 in the style of the midterm figures. Claude also wrote the caching and SHA-256 hashing in the training script, which store the signed distance fields and the weighted least-squares stencils once and check the dataset and cache files before they are reused. The training schedule of Section 7.11 was suggested by the assistant and used directly; it is the only part of the method whose idea came from an AI assistant. A second assistant, Grok (xAI), helped draft parts of Sections 7 and 8 and wrote the script that plots Figure 6. All experiments were designed, run and analysed by the author, and all code, results and text were checked by the author, who takes full responsibility for the content of this report.
