# -*- coding: utf-8 -*-
# Train the original midterm GINO benchmark on mesh pressure.
"""
Created on Thu Oct 22 23:50:50 2026

@author: sahaj
"""

import hashlib
import json
from pathlib import Path
import numpy as np
import pickle
import open3d as o3d
import torch
import time

from neuralop.models import GINO
from neuralop.layers.neighbor_search import native_neighbor_search
import pyvista as pv
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import matplotlib
matplotlib.use("Agg")                  # save plots without a display (cluster)
import matplotlib.pyplot as plt
#%% functions
def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()

def resolve_data_path(fname: str) -> Path:
    data_path = Path(__file__).resolve().parents[4] / "inputs" / "data" / fname
    # Resolve from this source file so the result directory can be the working directory.
    if not data_path.is_file():
        raise FileNotFoundError(f"Missing training dataset: {data_path}")
    return data_path

def load_or_compute_sdfs(data, cases, num_cases, grid_raw, cache_dir: Path, cache_name: str):
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / "cache_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    cache_file = cache_dir / cache_name

    if cache_file.exists() and manifest.get(cache_name) == sha256_file(cache_file):
        print(f"Loading verified SDF cache: {cache_file} (sha256: {manifest[cache_name][:12]}...)")
        sc = np.load(cache_file)
        for j, casen in enumerate(cases):
            for i in range(num_cases[j]):
                data[casen][i]["sdf_raw"] = sc[casen][i]
        return

    print(f"Computing SDFs and caching -> {cache_file} ...")
    sdfs = {}
    for j, casen in enumerate(cases):
        arr = np.empty((num_cases[j], *grid_raw.shape[:3], 1), dtype=np.float32)
        for i in range(num_cases[j]):
            car = data[casen][i]
            arr[i] = compute_sdf(car["vertices_raw"], car["triangles"], grid_raw)
            car["sdf_raw"] = arr[i]
        sdfs[casen] = arr
    np.savez(cache_file, **sdfs)
    manifest[cache_name] = sha256_file(cache_file)
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"Cached & hashed SDFs -> {cache_file.name} (sha256: {manifest[cache_name][:12]}...)")
def scale_xyz(x, x_min, x_max):
    length = x_max - x_min
    return (x - x_min) / length

def unscale_xyz(x_scaled, x_min, x_max):
    length = x_max - x_min
    return x_scaled * length + x_min

# generated using claude
def compute_sdf(vertices, triangles, grid):
    """Signed distance from every grid point to the car surface (negative inside)."""
    mesh = o3d.t.geometry.TriangleMesh()
    mesh.vertex.positions = o3d.core.Tensor(vertices.astype(np.float32))
    mesh.triangle.indices = o3d.core.Tensor(triangles.astype(np.int32))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(mesh)
    d = scene.compute_signed_distance(o3d.core.Tensor(grid.reshape(-1, 3)))
    return d.numpy().reshape(*grid.shape[:3], 1)            # (n, n, n, 1)

# memory-safe neighbour search, generated using claude
def chunked_search(data, queries, radius, return_norm=False, chunk=4096):
    """neuralop's neighbour search, done 4096 query points at a time to save memory."""
    idx, splits, offset = [], [torch.zeros(1, dtype=torch.long, device=queries.device)], 0
    for start in range(0, queries.shape[0], chunk):
        nb = native_neighbor_search(data, queries[start:start + chunk], radius, return_norm)
        idx.append(nb["neighbors_index"])
        splits.append(nb["neighbors_row_splits"][1:] + offset)
        offset += nb["neighbors_index"].shape[0]
    return {"neighbors_index": torch.cat(idx), "neighbors_row_splits": torch.cat(splits)}

def model_predict(car, model):
    result = model(input_geom=car["vertices_d"],
                latent_queries=grid_d,
                output_queries=car["vertices_d"],
                latent_features=car["sdf_d"],
                ada_in=car["velocity_d"])
    return result.flatten()

def L2_error(p_pred, p_true):
    return torch.linalg.norm(p_pred - p_true) / torch.linalg.norm(p_true)

def error_evaluate(casen, ncases, model):
    """Average relative L2 error on raw pressure, in PERCENT."""
    model.eval()
    error = 0.0
    with torch.no_grad():
        for i in range(ncases):
            car = data[casen][i]
            p_pred_raw = model_predict(car, model) * meta["p_std"] + meta["p_mean"]
            p_true_raw = car["p_d"] * meta["p_std"] + meta["p_mean"]
            error += L2_error(p_pred_raw, p_true_raw).item()
    return 100 * error / ncases

# VTK output generater using claude
def save_vtk(casen, i, model, filename):
    """Write one car with p_pred, p_true and p_diff (raw pressure) to a .vtk file."""
    car = data[casen][i]
    full = {"vertices_d": torch.from_numpy(car["vertices"]).unsqueeze(0).to(device),   # ALL vertices
            "sdf_d": car["sdf_d"], "velocity_d": car["velocity_d"]}                    # (training cars use a subset)
    model.eval()
    with torch.no_grad():
        p_pred = model_predict(full, model).cpu().numpy() * meta["p_std"] + meta["p_mean"]   # raw units
    p_true = car["p_raw"]
    faces = np.hstack([np.full((len(car["triangles"]), 1), 3), car["triangles"]]).ravel()  # [3, i, j, k, ...]
    mesh = pv.PolyData(car["vertices_raw"], faces)       # real-size car surface
    mesh["p_pred"] = p_pred.astype(np.float32)
    mesh["p_true"] = p_true.astype(np.float32)
    mesh["p_diff"] = (p_pred - p_true).astype(np.float32)
    mesh.save(filename)
    print(f"saved {filename}: {casen} car {i} ({car['id']})")

#%% Setup parameters
case = int(os.environ.get("GINO_CASE", "1"))
Ngrid = 32
RADIUS = 0.055
FOURIER_MODES = 12           # was 16: fewer Fourier modes -> much smaller model, less overfitting
HIDDEN_CHANNELS = 32         # was 64: narrower FNO -> less overfitting
WEIGHT_DECAY = 1e-3          # was 1e-4: stronger pull of weights toward zero -> less overfitting
device = "cuda"
EPOCHS = 200
LEARNRATE = 5e-4             # starting learning rate
OPTIMIZER = "RAdam"          # "RAdam", "NAdam" or "AdamW"
LR_FACTOR = 0.5              # multiply the learning rate by this when validation stops improving
LR_PATIENCE = 3              # ... after this many validation checks without improvement
MIN_LR = 1e-6                # never go below this learning rate
STOP_PATIENCE = 8            # early stopping: stop after this many validation checks without improvement
DROPOUT = 0.1
L2_LAMBDA = 1e-6             # explicit L2 regularization: adds L2_LAMBDA * sum(w^2) to the loss (0 = off)

N_TRAIN_POINTS = 10000       # vertices per training car used for TRAINING (evaluation uses all of them)
VAL_CHECKRATE = 5
np.random.seed(0)
torch.manual_seed(0)
#%% recording errors
t_arr = np.arange(1, EPOCHS + 1)           # epochs 1, 2, ..., EPOCHS
tl_arr = np.full(EPOCHS, np.nan)           # training loss
vl_arr = np.full(EPOCHS, np.nan)           # validation error (stays NaN when not checked)
lr_arr = np.full(EPOCHS, np.nan)           # learning rate used in each epoch
#%%
filename = resolve_data_path("car.pkl" if case == 1 else "ahmed.pkl")
data_sha = sha256_file(filename)
print(f"Loading {filename} (sha256: {data_sha[:12]}...) ...")
#%% load data
with open(filename, "rb") as f:
    data = pickle.load(f)
meta = data["meta"]
#%% make grid
x = np.linspace(0.0, 1.0, Ngrid, dtype=np.float32)
y = np.linspace(0.0, 1.0, Ngrid, dtype=np.float32)
z = np.linspace(0.0, 1.0, Ngrid, dtype=np.float32)
grid_xyz = np.stack(np.meshgrid(x, y, z, indexing="ij"), -1)
#%% scale each axis by its own length: x -> (x - x_min) / (x_max - x_min), and so on
lo = np.array([meta["x_min"], meta["y_min"], meta["z_min"]])    # tight box around ALL geometries
hi = np.array([meta["x_max"], meta["y_max"], meta["z_max"]])
grid_raw = (grid_xyz * (hi - lo) + lo).astype(np.float32)   # the same grid in original units
cases = ["train", "validation", "test"]
num_cases = [meta["n_train"], meta["n_validation"], meta["n_test"]]
#%% calculate or load SHA-256 verified SDFs in ORIGINAL units (true distances)
for j, casen in enumerate(cases):
    for i in range(num_cases[j]):
        car = data[casen][i]
        car["vertices"] = scale_xyz(car["vertices_raw"], lo, hi).astype(np.float32)   # per-axis scaled
cache_dir = Path(__file__).resolve().parents[4] / "results" / "gino" / "experiments" / "cache"
cache_name = f"sdf_old_train_case{case}_{Ngrid}x{Ngrid}x{Ngrid}_{data_sha[:12]}.npz"
load_or_compute_sdfs(data, cases, num_cases, grid_raw, cache_dir, cache_name)
#%% normalize the SDF with the mean and standard deviation of the TRAINING geometries
sdf_train = np.concatenate([data["train"][i]["sdf_raw"].ravel() for i in range(meta["n_train"])])
sdf_mean, sdf_std = sdf_train.mean(), sdf_train.std()
print(f"SDF (original units): mean {sdf_mean:.4f}, std {sdf_std:.4f}")
del sdf_train
#%% move everything to the GPU
grid_d = torch.from_numpy(grid_xyz).unsqueeze(0).to(device)
for j, casen in enumerate(cases):
    nic = num_cases[j]
    for i in range(nic):
        car = data[casen][i]
        car["sdf"] = ((car["sdf_raw"] - sdf_mean) / sdf_std).astype(np.float32)        # normalized SDF
        vertices, p = car["vertices"], car["p"]
        if casen == "train" and len(vertices) > N_TRAIN_POINTS:                   # training cars only
            sub = np.sort(np.random.choice(len(vertices), N_TRAIN_POINTS, replace=False))
            vertices, p = vertices[sub], p[sub]
        car["vertices_d"] = torch.from_numpy(vertices).unsqueeze(0).to(device)
        car["sdf_d"] = torch.from_numpy(car["sdf"]).unsqueeze(0).to(device)
        car["p_d"] = torch.from_numpy(p).to(device)
        car["velocity_d"] = torch.tensor([float(car["velocity"])], device=device)
        car["key"] = (casen, i)
print("calculated SDFs ")
#%% setup model
model = GINO(
    in_channels=1,
    out_channels=1,
    latent_feature_channels=1,
    gno_coord_dim=3,
    in_gno_radius=RADIUS,
    out_gno_radius=RADIUS,
    gno_use_torch_scatter=True,
    fno_n_modes=(FOURIER_MODES, FOURIER_MODES, FOURIER_MODES),
    fno_channel_mlp_dropout=DROPOUT,
    fno_hidden_channels=HIDDEN_CHANNELS,
    fno_n_layers=4,
    fno_norm="ada_in",
    fno_ada_in_dim=1,
    fno_ada_in_features=4,
).to(device)
for gno in (model.gno_in, model.gno_out):           # use the chunked search instead of all-at-once
    gno.neighbor_search.search_fn = chunked_search

#%% setup optimizer
# all three apply weight decay the AdamW way ("decoupled"), so only the update rule differs
if OPTIMIZER == "RAdam":
    optimizer = torch.optim.RAdam(model.parameters(), lr=LEARNRATE, weight_decay=WEIGHT_DECAY,
                                  decoupled_weight_decay=True)
elif OPTIMIZER == "NAdam":
    optimizer = torch.optim.NAdam(model.parameters(), lr=LEARNRATE, weight_decay=WEIGHT_DECAY,
                                  decoupled_weight_decay=True)
else:
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNRATE, weight_decay=WEIGHT_DECAY)
# lower the learning rate only when the validation error stops improving
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=LR_FACTOR,
                                                       patience=LR_PATIENCE, min_lr=MIN_LR)
torch.backends.cuda.matmul.allow_tf32 = True     # recommended by claude
#%% train
if L2_LAMBDA > 0:                                            # size check: the penalty should be small vs. the loss (~0.1-1)
    l2_start = sum(w.abs().pow(2).sum() for w in model.parameters()).item()
    print(f"L2 penalty at start: {L2_LAMBDA} x {l2_start:.1f} = {L2_LAMBDA * l2_start:.4f}")
best_error = float("inf")
checks_without_improvement = 0                               # for early stopping
for epoch in range(1, EPOCHS + 1):
    time_current = time.time()
    model.train()
    train_loss = 0.0
    for i in np.random.permutation(meta["n_train"]):
        car = data["train"][i]
        data_loss = L2_error(model_predict(car, model), car["p_d"])
        loss = data_loss
        if L2_LAMBDA > 0:                                    # explicit L2 penalty on all weights
            l2 = sum(w.abs().pow(2).sum() for w in model.parameters())   # .abs(): complex FNO weights too
            loss = data_loss + L2_LAMBDA * l2
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        train_loss += data_loss.detach()                     # record the data error only, without the penalty
    tl_arr[epoch - 1] = 100 * train_loss.item() / meta["n_train"]      # percent
    lr_used = optimizer.param_groups[0]["lr"]                           # learning rate used this epoch
    lr_arr[epoch - 1] = lr_used
    print(f"EPOCH: {epoch} train loss {tl_arr[epoch - 1]:.2f}% "
          f"lr {lr_used:.1e} ({time.time() - time_current:.0f}s)")

    # validate error
    if epoch % VAL_CHECKRATE == 0 or epoch == EPOCHS:
        val_error = error_evaluate("validation", meta["n_validation"], model)
        vl_arr[epoch - 1] = val_error
        scheduler.step(val_error)                                   # may lower the learning rate
        print(f" VALIDATION STEP: Validation error = {val_error:.2f}%")
        if val_error < best_error:
            best_error = val_error
            checks_without_improvement = 0
            torch.save(model.state_dict(), f"gino_case{case}_best.pt")
            print(" THIS WAS BEST CASE YET")
        else:
            checks_without_improvement += 1
            if checks_without_improvement >= STOP_PATIENCE:      # early stopping
                print(f" EARLY STOPPING at epoch {epoch}: no improvement in {STOP_PATIENCE} checks "
                      f"({STOP_PATIENCE * VAL_CHECKRATE} epochs)")
                break
# keep only the epochs that were actually run (fewer than EPOCHS if training stopped early)
t_arr, tl_arr, vl_arr, lr_arr = t_arr[:epoch], tl_arr[:epoch], vl_arr[:epoch], lr_arr[:epoch]
#%% test the best model
model.load_state_dict(torch.load(f"gino_case{case}_best.pt", weights_only=False))   # load from best case yet
train_error = error_evaluate("train", meta["n_train"], model)        # same measure as validation/test
val_error = error_evaluate("validation", meta["n_validation"], model)
test_error = error_evaluate("test", meta["n_test"], model)
print(f"best model, raw pressure:  train {train_error:.2f}%  |  validation {val_error:.2f}%  |  test {test_error:.2f}%")
#%%
i_train = np.random.randint(meta["n_train"])
i_test = np.random.randint(meta["n_test"])
save_vtk("train", i_train, model, f"case{case}_train_{i_train}.vtk")
save_vtk("test", i_test, model, f"case{case}_test_{i_test}.vtk")
#%% save loss history & final train / validation / test losses
np.savetxt(f"gino_case{case}_loss.dat",
           np.column_stack([t_arr, tl_arr, vl_arr, lr_arr]),      # 4 columns, one row per epoch
           header=(f"optimizer {OPTIMIZER}\n"
                   f"final_best_raw_pressure_error(%): train={train_error:.4f} validation={val_error:.4f} test={test_error:.4f}\n"
                   f"epoch train_loss(%) validation_error(%) learning_rate"),
           fmt=["%d", "%.6e", "%.6e", "%.3e"])
with open(f"gino_case{case}_final_losses.dat", "w") as f:
    f.write("split rel_l2_error_pct\n")
    f.write(f"train {train_error:.6f}\n")
    f.write(f"validation {val_error:.6f}\n")
    f.write(f"test {test_error:.6f}\n")
#%% plot loss history
from matplotlib.ticker import ScalarFormatter, NullFormatter

plt.rcParams['font.family'] = "serif"            # set fonts BEFORE creating the figure
plt.rcParams['font.serif'] = "DejaVu Serif"     # Times New Roman is not installed on the cluster
plt.rcParams['mathtext.fontset'] = "dejavuserif"

checked = ~np.isnan(vl_arr)                     # epochs where validation was computed

fig = plt.figure(figsize=(5, 5))
ax = fig.gca()
plt.plot(t_arr, tl_arr, "-", label="Train")
plt.plot(t_arr[checked], vl_arr[checked], "o-", markersize=4, label="Validation")

plt.yscale('log')
ax.set_yticks([5, 10, 20, 50])                       # plain numbers instead of 10^1, 2x10^1, ...
ax.yaxis.set_major_formatter(ScalarFormatter())
ax.yaxis.set_minor_formatter(NullFormatter())        # no labels on the in-between ticks
ax.tick_params(axis="both", which="both", length=6, width=1.5)   # minor tick marks as long as major
ax.set_xticks(np.arange(0, len(t_arr) + 1, 50))      # 0, 50, 100, ...

plt.ylabel('Error (%)', fontsize=20)
plt.xlabel('Epoch', fontsize=20)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
for location in ['left', 'right', 'top', 'bottom']:
    ax.spines[location].set_linewidth(2)
ax.legend(loc="upper right", fontsize=14)
plt.grid(which="both", alpha=0.4)
plt.savefig(f"gino_case{case}_loss.png", dpi=900, bbox_inches="tight")
