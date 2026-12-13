# -*- coding: utf-8 -*-
"""
Final model: train and test on ShapeNet cars (case 1) or Ahmed bodies (case 2).
Run from the package folder:  GINO_CASE=1 python -u final_final/train.py
Helper functions were written with help from Claude.
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import csv
import hashlib
import io
import json
import math
import pickle
import time
from pathlib import Path

tier_dir = Path(__file__).resolve().parent.parent      # the package folder

import numpy as np
import optuna
import open3d as o3d
import pyvista as pv
from scipy.spatial import cKDTree
from scipy.stats import rankdata
import torch
import torch.nn as nn
from sklearn.cluster import KMeans
from sklearn.decomposition import KernelPCA

from neuralop.layers.embeddings import SinusoidalEmbedding
from neuralop.layers.fno_block import FNOBlocks

import matplotlib
matplotlib.use("Agg")                  # save plots without a display (cluster)
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, NullFormatter

#%% functions
def scale_xyz(x, x_min, x_max):
    return (x - x_min) / (x_max - x_min)

def surface_queries(vertices, lo, hi, fold_x=False):
    coords = scale_xyz(vertices, lo, hi).astype(np.float32)
    if fold_x:
        # In half-box coordinates x=1 is the shared center plane.
        coords[:, 0] = np.minimum(coords[:, 0], 2.0 - coords[:, 0])
    return coords

def sha256_file(path, chunk_size=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()

def compute_sdf(vertices, triangles, grid):
    """Signed distance from every grid point to the surface (negative inside, positive outside)."""
    mesh = o3d.t.geometry.TriangleMesh()
    mesh.vertex.positions = o3d.core.Tensor(vertices.astype(np.float32))
    mesh.triangle.indices = o3d.core.Tensor(triangles.astype(np.int32))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(mesh)
    d = scene.compute_signed_distance(o3d.core.Tensor(grid.reshape(-1, 3).astype(np.float32)))
    return d.numpy().reshape(*grid.shape[:3])            # (nx, ny, nz)

def predict_iso_grid(train_cars, lo, hi, target_budget=64**3, min_n=32, max_n=128, probe_n=128, n_probe=30, axis_multiple=4):
    """Allocate grid axes from exterior SDF gradients under a target point budget."""
    print(f"Probing outside-body SDF gradients on {probe_n}^3 grid across {min(n_probe, len(train_cars))} training cases...")
    xs = np.linspace(0.0, 1.0, probe_n, dtype=np.float32)
    grid_unit = np.stack(np.meshgrid(xs, xs, xs, indexing="ij"), -1)
    grid_raw = (grid_unit * (hi - lo) + lo).astype(np.float32)

    idx_probe = np.linspace(0, len(train_cars) - 1, min(n_probe, len(train_cars)), dtype=int)
    g_sum = np.zeros(3, dtype=np.float64)
    t0 = time.time()
    for count, idx in enumerate(idx_probe, 1):
        car = train_cars[int(idx)]
        sdf = compute_sdf(car["vertices_raw"], car["triangles"], grid_raw)
        outside = sdf > 0.0                               # strictly outside the body
        gx, gy, gz = np.gradient(sdf)
        g_sum[0] += np.abs(gx[outside]).mean()
        g_sum[1] += np.abs(gy[outside]).mean()
        g_sum[2] += np.abs(gz[outside]).mean()
        if count % 10 == 0 or count == len(idx_probe):
            print(f"  probe {count}/{len(idx_probe)} ({time.time() - t0:.1f}s)")
    g_mean = g_sum / len(idx_probe)

    # Redistribute the point budget among free axes when an axis hits a bound.
    dims = np.zeros(3, dtype=np.float64)
    free = [0, 1, 2]
    rem = float(target_budget)
    while free:
        g_free = g_mean[free]
        cand = ((rem / np.prod(g_free)) ** (1.0 / len(free))) * g_free
        clamped = False
        for i, ax in enumerate(list(free)):
            if cand[i] < min_n:
                dims[ax] = min_n
                rem /= min_n
                free.remove(ax)
                clamped = True
            elif cand[i] > max_n:
                dims[ax] = max_n
                rem /= max_n
                free.remove(ax)
                clamped = True
        if not clamped:
            for i, ax in enumerate(free):
                dims[ax] = cand[i]
            break

    if axis_multiple == 1 and not np.isclose(np.prod(dims), target_budget):
        # Simultaneous axis clamping can leave a feasible budget unused. Rebalance by scale.
        scores = np.maximum(g_mean, max(float(g_mean.max()), 1e-12) * 1e-6)
        low, high = 0.0, max_n / float(scores.min())
        for _ in range(64):
            mid = (low + high) / 2.0
            if np.prod(np.clip(mid * scores, min_n, max_n)) < target_budget:
                low = mid
            else:
                high = mid
        dims = np.clip(0.5 * (low + high) * scores, min_n, max_n)

    grid_shape = tuple(int(np.clip(round(d / axis_multiple) * axis_multiple, min_n, max_n)) for d in dims)
    modes = tuple(int(max(4, min(n // 2 - 2, round(n * 0.375 / 2.0) * 2))) for n in grid_shape)
    print(f"Auto grid (target {target_budget:,} points): outside |dT|={np.round(g_mean, 4).tolist()} -> "
          f"grid={grid_shape} ({np.prod(grid_shape):,} pts), modes={modes}")
    return grid_shape, modes

def load_or_compute_sdfs(data, cases, num_cases, grid_raw, cache_dir, cache_name):
    """SHA-256 verified SDF cache so we never recompute SDFs twice."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / "cache_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    cache_file = cache_dir / cache_name

    if cache_file.exists() and manifest.get(cache_name) == sha256_file(cache_file):
        print(f"Loading verified SDF cache: {cache_file.name} (sha256: {manifest[cache_name][:12]}...)")
        with np.load(cache_file) as sc:
            for casen, n_cases in zip(cases, num_cases):
                if n_cases == 0:
                    continue
                # Each archive lookup loads the entire split. Keep one shared backing array.
                split_sdfs = sc[casen]
                for i in range(n_cases):
                    data[casen][i]["sdf_raw"] = split_sdfs[i]
        print("Loaded cached SDFs for all requested splits.", flush=True)
        return

    print(f"Computing {grid_raw.shape[:3]} SDFs and caching -> {cache_file.name} ...")
    sdfs = {}
    for j, casen in enumerate(cases):
        arr = np.empty((num_cases[j], *grid_raw.shape[:3]), dtype=np.float32)
        for i in range(num_cases[j]):
            car = data[casen][i]
            arr[i] = compute_sdf(car["vertices_raw"], car["triangles"], grid_raw)
            car["sdf_raw"] = arr[i]
        sdfs[casen] = arr
    np.savez(cache_file, **sdfs)
    manifest[cache_name] = sha256_file(cache_file)
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"Cached & hashed SDFs (sha256: {manifest[cache_name][:12]}...)")

def compute_surface_geometry(vertices, triangles):
    """Compute mesh geometry for the decoder and aerodynamic loads."""
    v0 = vertices[triangles[:, 0]]
    v1 = vertices[triangles[:, 1]]
    v2 = vertices[triangles[:, 2]]
    tri_area_vec = 0.5 * np.cross(v1 - v0, v2 - v0)       # outward area-weighted normal per triangle

    n_verts = len(vertices)
    area_vec = np.zeros((n_verts, 3), dtype=np.float64)
    for col in range(3):
        np.add.at(area_vec, triangles[:, col], tri_area_vec / 3.0)

    # Moment arm r - r0 around area-weighted body centroid r0
    area_mag = np.linalg.norm(area_vec, axis=1, keepdims=True)
    centroid = (area_mag * vertices).sum(axis=0, keepdims=True) / (area_mag.sum() + 1e-12)
    r_arm = (vertices - centroid).astype(np.float32)

    # Edge-wise changes in unit normals give a mesh-only curvature proxy.
    e01 = triangles[:, [0, 1]]
    e12 = triangles[:, [1, 2]]
    e20 = triangles[:, [2, 0]]
    edges = np.vstack([e01, e12, e20])
    u, v = edges[:, 0], edges[:, 1]
    dist = np.linalg.norm(vertices[u] - vertices[v], axis=1) + 1e-12

    n_unit = area_vec / (area_mag + 1e-12)
    curv_edge = np.linalg.norm(n_unit[u] - n_unit[v], axis=1) / dist

    k_sum = np.zeros(n_verts, dtype=np.float64)
    deg = np.zeros(n_verts, dtype=np.float64)
    np.add.at(k_sum, u, curv_edge)
    np.add.at(k_sum, v, curv_edge)
    np.add.at(deg, u, 1.0)
    np.add.at(deg, v, 1.0)
    degree = np.maximum(deg, 1.0)
    k_s = np.log1p(k_sum / degree)
    k_s = k_s / (k_s.mean() + 1e-12)

    return area_vec.astype(np.float32), r_arm, n_unit.astype(np.float32), k_s.astype(np.float32)

def draw_adaptive_cases(scores, anchors, budget, rng):
    """Keep anchors and sample other cases by score without replacement."""
    needed = budget - len(anchors)
    if needed == 0:
        return anchors.copy()
    candidates = np.setdiff1d(np.arange(len(scores)), anchors)
    eligible_scores = scores[candidates]
    weights = np.sqrt(eligible_scores / (eligible_scores.mean() + 1e-12)) + 1.0
    drawn = rng.choice(candidates, size=needed, replace=False, p=weights / weights.sum())
    return np.sort(np.concatenate((anchors, drawn)))


def select_cases_svd_kmeans(
    train_cars, energy_cutoff=0.999, n_modes=None, n_select=None, seed=0, save_path=None, *,
    field_key="sdf_raw", pca_mode="svd",
):
    """Linear SVD/PCA or nonlinear RBF KernelPCA embedding with r modes (spectral energy) ->
    K-Means with K = n_select clusters (the training budget, decoupled from r as in Nayak &
    Goswami 2509.06154) -> keep the case closest to each centroid."""
    if pca_mode not in ("svd", "kpca"):
        raise ValueError(f"Unsupported pca_mode: {pca_mode!r} (expected 'svd' or 'kpca').")
    sdf_shape = train_cars[0][field_key].shape
    sdf_dim = int(np.prod(sdf_shape))
    X = np.stack([c[field_key].ravel() for c in train_cars], axis=0).astype(np.float32, copy=False)
    X_mean = X.mean(axis=0, keepdims=True)
    X -= X_mean
    X_c = X

    # Include inlet velocity if it varies across cases (e.g. Ahmed Body)
    vels = np.array([float(c["velocity_raw"]) for c in train_cars], dtype=np.float32)
    if vels.std() > 1e-6:
        v_feat = ((vels - vels.mean()) / vels.std())[:, None] * np.sqrt(X_c.var() * X_c.shape[1] * 0.05)
        X_c = np.hstack([X_c, v_feat])

    centered = torch.from_numpy(X_c)
    Vh = None
    kernel_gamma = None
    if pca_mode == "kpca":
        # Nonlinear RBF Kernel PCA with scale-invariant median-distance bandwidth.
        n_samples = centered.shape[0]
        sq_dists = torch.cdist(centered, centered, p=2.0).pow(2)
        if n_samples > 1:
            tri_i, tri_j = torch.triu_indices(n_samples, n_samples, offset=1)
            med_sq = float(torch.median(sq_dists[tri_i, tri_j]).item())
        else:
            med_sq = 1.0
        kernel_gamma = 1.0 / max(2.0 * med_sq, 1e-12)
        gram = torch.exp(-kernel_gamma * sq_dists).numpy().astype(np.float64, copy=False)
        kpca = KernelPCA(
            n_components=n_samples, kernel="precomputed", eigen_solver="dense",
            remove_zero_eig=False, random_state=seed,
        )
        kpca_coords = kpca.fit_transform(gram)
        eigs = torch.from_numpy(np.asarray(kpca.eigenvalues_, dtype=np.float64)).clamp_min(0.0)
        S = eigs.sqrt()
        energy = eigs.cumsum(dim=0)
    else:
        if save_path is None and centered.shape[0] < centered.shape[1]:
            # The case Gram matrix gives the same left SVD coordinates without allocating grid-size right modes.
            eigenvalues, eigenvectors = torch.linalg.eigh(centered @ centered.T)
            U = eigenvectors.flip((1,))
            S = eigenvalues.flip((0,)).clamp_min(0).sqrt()
        else:
            U, S, Vh = torch.linalg.svd(centered, full_matrices=False)
        energy = (S ** 2).cumsum(dim=0)

    cum_energy = energy / energy[-1] if energy[-1] > 0 else torch.ones_like(energy)
    if n_modes is None:                                    # r from spectral energy
        r = int(torch.searchsorted(cum_energy, energy_cutoff).item()) + 1
    else:                                                  # r fixed by hand
        r = int(n_modes)
    r = max(1, min(r, len(train_cars), int(S.shape[0])))
    r_energy = float(cum_energy[r - 1].item())
    n_all = len(train_cars)
    K = r if n_select is None else int(min(max(n_select, 1), n_all))   # K = training budget, not r

    if pca_mode == "kpca":
        coords = np.asarray(kpca_coords[:, :r], dtype=np.float32)
    else:
        coords = (U[:, :r] * S[:r]).numpy()
    if K >= n_all:                                         # full budget: keep every case, no clustering
        labels = np.arange(n_all)
        centers = coords.copy()
        dists_to_center = np.zeros(n_all, dtype=np.float32)
        selected = list(range(n_all))
    else:
        km = KMeans(n_clusters=K, random_state=seed, n_init=10)
        labels = km.fit_predict(coords)
        centers = km.cluster_centers_
        dists_to_center = np.linalg.norm(coords - centers[labels], axis=1)
        selected = []
        for k in range(K):
            members = np.where(labels == k)[0]
            if len(members):
                selected.append(int(members[np.argmin(dists_to_center[members])]))
        if len(selected) < K:
            # Degenerate fields can produce fewer than K occupied clusters.
            unselected = np.setdiff1d(np.arange(n_all), selected)
            farthest = np.argsort(-dists_to_center[unselected], kind="stable")
            selected.extend(unselected[farthest[:K - len(selected)]].tolist())
        selected.sort()

    if save_path is not None:
        all_ids = np.array([str(c["id"]) for c in train_cars])
        save_payload = dict(
            pca_mode=np.array(pca_mode),
            singular_values=S.numpy().astype(np.float32),
            cum_energy=cum_energy.numpy().astype(np.float32),
            energy_cutoff=np.float32(energy_cutoff),
            r=np.int32(r),
            K=np.int32(K),
            coords=coords.astype(np.float32),
            cluster_labels=labels.astype(np.int32),
            cluster_centers=np.asarray(centers, dtype=np.float32),
            cluster_dists=dists_to_center.astype(np.float32),
            selected_indices=np.array(selected, dtype=np.int32),
            selected_ids=all_ids[selected],
            all_train_ids=all_ids,
            all_train_vels=vels,
            sdf_mean=X_mean.reshape(sdf_shape).astype(np.float32),
        )
        if Vh is not None:
            n_save_modes = min(16, r)
            save_payload["top_modes_sdf"] = Vh[:n_save_modes, :sdf_dim].numpy().astype(np.float32).reshape(n_save_modes, *sdf_shape)
        if kernel_gamma is not None:
            save_payload["kernel_gamma"] = np.float64(kernel_gamma)
        np.savez_compressed(save_path, **save_payload)
        print(f"Saved {pca_mode.upper()} & K-Means analysis -> {Path(save_path).name}")

    label_tag = "RBF KernelPCA" if pca_mode == "kpca" else "SVD"
    print(f"{label_tag} + K-Means: r = {r} modes ({r_energy*100:.2f}% spectral energy) | K = {K} clusters -> "
          f"retained {len(selected)}/{len(train_cars)} training cases")
    return selected, labels, r, r_energy, K, dists_to_center

def cluster_centrality_ranks(labels, distances):
    """Rank each car against its own cluster, with higher ranks nearer the centroid."""
    ranks = np.empty(len(labels), dtype=np.float64)
    for cluster in np.unique(labels):
        members = labels == cluster
        ranks[members] = (rankdata(-distances[members]) - 0.5) / np.count_nonzero(members)
    return ranks

def solve_row0(V_b, w_b, cond_max):
    # batched SVD pseudo-inverse A = (WV)^+ W (Seo & Mittal Eq. 17), row 0 = value at the wall
    WV = V_b * w_b.unsqueeze(-1)
    U, S, Vh = torch.linalg.svd(WV, full_matrices=False)
    cond = S[:, 0] / (S[:, -1] + 1e-12)
    a0 = torch.einsum("bk,bmk->bm", Vh[:, :, 0] / (S + 1e-12), U) * w_b
    bad = (cond > cond_max) | (a0.abs().sum(dim=1) > 5.0) | (~torch.isfinite(a0).all(dim=1))
    return a0, bad

def compute_wls_stencil(verts_unit, grid_xyz, sdf_raw, M=24, cond_max=1e4, device="cpu"):
    """Seo & Mittal (JCP 2011) fluid-side (SDF > 0) quadratic WLS polynomial interpolation stencil."""
    # Scale into grid-index coordinates so anisotropic grids (e.g. 16x32x64) form well-conditioned 3D stencils
    grid_scale = np.array([grid_xyz.shape[0] - 1, grid_xyz.shape[1] - 1, grid_xyz.shape[2] - 1], dtype=np.float32)
    grid_idx_pts = (grid_xyz.reshape(-1, 3) * grid_scale).astype(np.float32)
    verts_idx_pts = (verts_unit * grid_scale).astype(np.float32)

    fluid_ids = np.flatnonzero(sdf_raw.ravel() > 0.0)
    fluid_pts = grid_idx_pts[fluid_ids]

    tree = cKDTree(fluid_pts)
    dists, local_idx = tree.query(verts_idx_pts, k=M)
    grid_idx = fluid_ids[local_idx].astype(np.int32)               # (N, M) flat indices into 3D grid

    R = np.maximum(1.05 * dists[:, -1:], 1e-6).astype(np.float32)  # adaptive radius per vertex (Eq. 16)
    w_np = (0.5 * (1.0 + np.cos(np.pi * dists / R))).astype(np.float32)
    dx = (fluid_pts[local_idx] - verts_idx_pts[:, None, :]) / R[:, :, None]  # scaled local coords (N, M, 3)


    n_verts = len(verts_unit)
    wls_w = np.empty((n_verts, M), dtype=np.float32)
    n_quad, n_lin, n_cos = 0, 0, 0
    chunk = 8192
    with torch.no_grad():
        for start in range(0, n_verts, chunk):
            end = min(start + chunk, n_verts)
            d_t = torch.from_numpy(dx[start:end]).to(device)
            w_t = torch.from_numpy(w_np[start:end]).to(device)
            x, y, z = d_t[:, :, 0], d_t[:, :, 1], d_t[:, :, 2]
            ones = torch.ones_like(x)
            # N = 2 quadratic Vandermonde (L = 10, Table 1 of Seo & Mittal 2011)
            V2 = torch.stack([ones, x, y, z, x * x, y * y, z * z, x * y, x * z, y * z], dim=-1)
            a0, bad2 = solve_row0(V2, w_t, cond_max)
            n_quad += int((~bad2).sum().item())

            if bad2.any():
                # Fallback 1: N = 1 linear WLS (L = 4) for ill-conditioned thin-gap vertices
                a1, bad1 = solve_row0(V2[bad2, :, :4], w_t[bad2], cond_max)
                n_lin += int((~bad1).sum().item())
                if bad1.any():
                    # Fallback 2: pure positive cosine weights
                    w_fb = w_t[bad2][bad1]
                    a1[bad1] = w_fb / (w_fb.sum(dim=1, keepdim=True) + 1e-12)
                    n_cos += int(bad1.sum().item())
                a0[bad2] = a1

            wls_w[start:end] = a0.cpu().numpy()

    return grid_idx, wls_w, (n_quad, n_lin, n_cos)

def load_or_compute_wls(data, cases, num_cases, grid_xyz, lo, hi, cache_dir, cache_name, M=24, device="cpu", fold_x=False):
    """SHA-256 verified caching of Seo & Mittal (2011) fluid-side WLS stencils."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / cache_name
    manifest_path = cache_dir / "cache_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    if cache_path.exists() and manifest.get(cache_name) == sha256_file(cache_path):
        print(f"Loading SHA-256 verified WLS stencil cache: {cache_path}")
        z = np.load(cache_path)
        for j, casen in enumerate(cases):
            for i in range(num_cases[j]):
                data[casen][i]["wls_idx"] = z[f"{casen}_idx_{i}"]
                data[casen][i]["wls_w"] = z[f"{casen}_w_{i}"]
        return

    print(f"Computing Seo & Mittal (2011) fluid-side quadratic WLS stencils (M={M})...")
    t0 = time.time()
    arrays = {}
    tot_q, tot_l, tot_c = 0, 0, 0
    for j, casen in enumerate(cases):
        for i in range(num_cases[j]):
            car = data[casen][i]
            verts_unit = surface_queries(car["vertices_raw"], lo, hi, fold_x=fold_x)
            idx, w, (nq, nl, nc) = compute_wls_stencil(verts_unit, grid_xyz, car["sdf_raw"], M=M, device=device)
            car["wls_idx"] = idx
            car["wls_w"] = w
            arrays[f"{casen}_idx_{i}"] = idx
            arrays[f"{casen}_w_{i}"] = w
            tot_q += nq; tot_l += nl; tot_c += nc
    tot = max(tot_q + tot_l + tot_c, 1)
    print(f"WLS stencils done in {time.time() - t0:.1f}s | "
          f"N=2 quad: {100*tot_q/tot:.1f}% | N=1 lin: {100*tot_l/tot:.1f}% | cos fallback: {100*tot_c/tot:.2f}%")
    np.savez_compressed(cache_path, **arrays)
    manifest[cache_name] = sha256_file(cache_path)
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"Saved SHA-256 verified WLS cache -> {cache_path}")

def make_model(n_modes, hidden_channels=64, n_layers=4, dropout=0.1, tfno_rank=0.25):
    # the model is just a dictionary of PyTorch layers; model_forward() below runs them in order
    vel_emb = SinusoidalEmbedding(in_channels=1, num_frequencies=2)
    model = nn.ModuleDict()
    model["lift"] = nn.Conv3d(4, hidden_channels, kernel_size=1)       # [SDF, x, y, z] -> C channels
    model["vel_emb"] = vel_emb                                         # inlet speed -> AdaIN input
    model["fno_blocks"] = FNOBlocks(                                   # Tucker TFNO blocks
        in_channels=hidden_channels,
        out_channels=hidden_channels,
        n_modes=n_modes,
        n_layers=n_layers,
        factorization="tucker",
        rank=tfno_rank,
        norm="ada_in",
        ada_in_features=vel_emb.out_channels,
        fno_skip="linear",
        channel_mlp_skip="soft-gating",
        channel_mlp_dropout=dropout,
    )
    model["decoder"] = nn.Sequential(                                  # surface MLP
        nn.Linear(hidden_channels + 7, hidden_channels * 2),           # WLS features + xyz + unit normal + curvature
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_channels * 2, hidden_channels),
        nn.GELU(),
        nn.Linear(hidden_channels, 1),
    )
    return model

def model_forward(model, latent_in, surface_features, wls_idx, wls_w, velocity_d):
    # inlet speed sets the AdaIN scale and shift in every block
    emb = model["vel_emb"](velocity_d.view(1, 1)).squeeze(0)
    for norm_layer in model["fno_blocks"].norm:
        norm_layer.set_embedding(emb)

    h = model["lift"](latent_in)                                       # (1, C, Nx, Ny, Nz)
    for i in range(N_LAYERS):
        h = model["fno_blocks"](h, i)

    # Seo & Mittal (2011) fluid-side WLS: grid -> surface vertices
    h_flat = h.flatten(start_dim=2).squeeze(0)                         # (C, Nx*Ny*Nz)
    n_verts = wls_idx.shape[0]
    if n_verts <= 8192:
        sampled = torch.einsum("cnm,nm->nc", h_flat[:, wls_idx], wls_w)
    else:
        chunks = []
        for s in range(0, n_verts, 8192):                              # 8192 vertices at a time to save memory
            e = min(s + 8192, n_verts)
            chunks.append(torch.einsum("cnm,nm->nc", h_flat[:, wls_idx[s:e]], wls_w[s:e]))
        sampled = torch.cat(chunks, dim=0)

    sampled = model["decoder"](torch.cat([sampled, surface_features], dim=-1))
    return sampled.squeeze(-1), h                                      # pressure at vertices, latent field

#%% automatic loss weights (Wang et al. 2021): plain functions + one dictionary
def grad_norm(loss, h):
    # size of d(loss)/dh, without touching the .grad buffers
    if not loss.requires_grad:
        return None
    g = torch.autograd.grad(loss, [h], retain_graph=True, create_graph=False, allow_unused=True)[0]
    if g is None:
        return None
    val = float(torch.sum(g.detach().float() ** 2).item())
    if not math.isfinite(val):
        return None
    norm = math.sqrt(val)
    return norm if math.isfinite(norm) else None

def update_weights(lw, data_loss, aux_losses, h):
    # move each lambda toward beta * |grad data| / |grad term|, clipped, then smoothed (EMA)
    g_data = grad_norm(data_loss, h)
    if g_data is None or g_data <= 1e-12:
        return
    lw["grad_sums"]["data"] = lw["grad_sums"].get("data", 0.0) + g_data
    lw["grad_counts"]["data"] = lw["grad_counts"].get("data", 0) + 1
    for name in loss_term_names:
        g_k = grad_norm(aux_losses[name], h)
        if g_k is None or g_k <= 1e-12:
            continue
        lw["grad_sums"][name] = lw["grad_sums"].get(name, 0.0) + g_k
        lw["grad_counts"][name] = lw["grad_counts"].get(name, 0) + 1
        target = TARGET_RATIOS[name] * (g_data / (g_k + 1e-12))
        clipped = max(LOSS_BALANCE_MIN, min(MAX_WEIGHTS[name], target))
        lw["weights"][name] = (1.0 - LOSS_BALANCE_ALPHA) * lw["weights"][name] + LOSS_BALANCE_ALPHA * clipped

def total_loss(lw, data_loss, aux_losses, h, update=True):
    # data loss keeps weight 1; the four other terms get the lambdas
    if update:
        lw["step_count"] += 1
        if lw["step_count"] == 1 or lw["step_count"] % LOSS_BALANCE_EVERY == 0:
            update_weights(lw, data_loss, aux_losses, h)
    total = data_loss
    for name in loss_term_names:
        w = lw["weights"][name]
        total = total + w * aux_losses[name]
        if update:
            lw["weight_sums"][name] += w
    if update:
        lw["epoch_steps"] += 1
    return total

def end_epoch_loss_weights(lw, epoch):
    # store the mean lambdas and gradient norms of this epoch, then reset the sums
    steps = max(lw["epoch_steps"], 1)
    mean_weights = {}
    for name in loss_term_names:
        if lw["epoch_steps"] > 0:
            mean_weights[name] = lw["weight_sums"][name] / steps
        else:
            mean_weights[name] = lw["weights"][name]
    mean_grads = {}
    for name in lw["grad_sums"]:
        if lw["grad_counts"].get(name, 0) > 0:
            mean_grads[name] = lw["grad_sums"][name] / lw["grad_counts"][name]
    lw["history"].append({
        "epoch": int(epoch),
        "weights": {k: round(float(v), 6) for k, v in mean_weights.items()},
        "grad_norms": {k: round(float(v), 6) for k, v in mean_grads.items()},
    })
    lw["weight_sums"] = {n: 0.0 for n in loss_term_names}
    lw["grad_sums"] = {}
    lw["grad_counts"] = {}
    lw["epoch_steps"] = 0

def L2_error(p_pred, p_true, weights=None):
    residual = p_pred - p_true
    if weights is not None:
        scale = weights.sqrt()
        residual = scale * residual
        p_true = scale * p_true
    return torch.linalg.norm(residual) / (torch.linalg.norm(p_true) + 1e-12)

@torch.no_grad()
def vertex_rad_weights(residual, triangles):
    """Use FINAL's smoothed, gently capped residual weights on one surface."""
    t = np.asarray(triangles, dtype=np.int64)
    edges = np.vstack((t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]))
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    edges = edges[(edges[:, 0] >= 0) & (edges[:, 0] != edges[:, 1]) & (edges[:, 1] < len(residual))]
    src, dst = torch.from_numpy(np.vstack((edges, edges[:, ::-1])).T.copy()).to(device)
    values = torch.from_numpy(residual).to(device)
    degree = torch.zeros_like(values).index_add_(0, dst, torch.ones_like(src, dtype=values.dtype))
    for _ in range(2):
        neighbors = torch.zeros_like(values).index_add_(0, dst, values[src])
        values = (values + neighbors) / (1.0 + degree)
    scores = values.clamp_min(0.0).sqrt()
    weights = scores / (scores.mean() + 1e-12) + 3.0
    weights = weights / weights.mean()
    for _ in range(3):
        weights = weights.clamp_max(3.0)
        weights = weights / weights.mean()
    return weights.cpu().numpy()

def ahmed_sampling_probabilities(weights):
    probabilities = {}
    if case == 2:
        for i, vertex_weights in weights.items():
            p = vertex_weights.astype(np.float64)
            probabilities[i] = p / p.sum()
    return probabilities

def vertical_bc_components(h, floor_axis):
    """Soft mixed vertical BC components: Neumann (dh/dn = 0) at bottom floor and Dirichlet (h = 0) at top sky."""
    dim = 2 + floor_axis                                               # spatial dim in (1, C, Nx, Ny, Nz)
    spec = torch.fft.rfft(h, dim=dim)
    k = torch.arange(spec.shape[dim], device=h.device, dtype=h.dtype)
    k = k.view([1 if d != dim else -1 for d in range(h.ndim)])

    # Weighted sine modes = spectral normal derivative dh/dn at the bottom floor (y=0)
    floor_deriv = (k * spec.imag).sum(dim=dim)
    neumann_bottom = (floor_deriv ** 2).mean() / ((spec.real ** 2 + spec.imag ** 2).mean() + 1e-12)

    # Top sky boundary slice -> Dirichlet decay h(top) = 0
    top_slice = torch.index_select(h, dim=dim, index=torch.tensor([h.shape[dim] - 1], device=h.device))
    dirichlet_top = (top_slice ** 2).mean() / ((h ** 2).mean() + 1e-12)
    return neumann_bottom, dirichlet_top

def force_moment_components(p_pred, p_true, area_vec, r_arm):
    """Integrated aerodynamic force (lift, drag, side) and moment (roll, pitch, yaw) conservation terms."""
    f_pred = (p_pred[:, None] * area_vec).sum(dim=0)
    f_true = (p_true[:, None] * area_vec).sum(dim=0)
    m_pred = torch.linalg.cross(r_arm, p_pred[:, None] * area_vec, dim=1).sum(dim=0)
    m_true = torch.linalg.cross(r_arm, p_true[:, None] * area_vec, dim=1).sum(dim=0)

    loss_f = torch.linalg.norm(f_pred - f_true) / (torch.linalg.norm(f_true) + 1e-12)
    loss_m = torch.linalg.norm(m_pred - m_true) / (torch.linalg.norm(m_true) + 1e-12)
    return loss_f, loss_m

def sample_load_vertices(car, pressure_vertices, rng):
    """Draw an independent surface quadrature sample and share one model forward."""
    probabilities = car["load_probabilities"]
    draws = rng.choice(len(probabilities), AHMED_LOAD_VERTICES, replace=True, p=probabilities)
    load_vertices, counts = np.unique(draws, return_counts=True)
    vertices, rows = np.unique(np.concatenate((pressure_vertices, load_vertices)), return_inverse=True)
    # Keep multiplicity when merging duplicate draws to estimate the full surface sum.
    correction = counts / (AHMED_LOAD_VERTICES * probabilities[load_vertices])
    return vertices, rows, load_vertices, correction.astype(np.float32)

@torch.no_grad()
def pressure_errors(cars, model, vertex_residuals=None):
    """Return an unweighted full-surface pressure error in percent for each case."""
    model.eval()
    errors = []
    for car in cars:
        pred_norm, _ = model_forward(model, *model_inputs(car))
        cp_pred = pred_norm * cp_std + cp_mean
        p_pred_raw = cp_pred * car["q_dyn"]
        p_true = car["p_raw_d"].to(device)
        errors.append(100.0 * L2_error(p_pred_raw, p_true).item())
        if vertex_residuals is not None:
            vertex_residuals.append((p_pred_raw - p_true).abs().cpu().numpy())
    return np.asarray(errors, dtype=np.float64)

@torch.no_grad()
def save_vtk(casen, i, model, filename):
    """Write one car with p_pred, p_true and p_diff (raw pressure) to a .vtk file."""
    car = data[casen][i]
    model.eval()
    pred_norm, _ = model_forward(model, *model_inputs(car))
    p_pred = (pred_norm * cp_std + cp_mean).cpu().numpy() * car["q_dyn"]
    p_true = car["p_raw"]
    faces = np.hstack([np.full((len(car["triangles"]), 1), 3, dtype=np.int32), car["triangles"]]).ravel()
    mesh = pv.PolyData(car["vertices_raw"], faces)
    mesh["p_pred"] = p_pred.astype(np.float32)
    mesh["p_true"] = p_true.astype(np.float32)
    mesh["p_diff"] = (p_pred - p_true).astype(np.float32)
    mesh.save(str(filename))
    print(f"saved {filename}: {casen} car {i} ({car['id']})")

#%% settings
case = int(os.environ.get("GINO_CASE", "1"))
if case not in (1, 2):
    raise ValueError("Expected case 1 (ShapeNet Cars) or case 2 (Ahmed Body).")
use_half_box = case == 1
use_vertex_rad = case == 2
FLOOR_AXIS = 1 if case == 1 else 2

HIDDEN_CHANNELS = 64
N_LAYERS = 4
TFNO_RANK = 0.25             # Tucker factorization rank fraction
DROPOUT = 0.1
WEIGHT_DECAY = 1e-3
LEARNRATE = 1e-3
BASE_EPOCHS = 120
EPOCHS = 2 * BASE_EPOCHS
STAGE1_EPOCHS = 60
RESTART_LR = LEARNRATE * 0.1
EXTENSION_LR = 3e-5
BC_WEIGHT = 0.05             # soft Neumann-bottom + Dirichlet-top vertical BC weight
FM_WEIGHT = 0.05             # integrated force (lift/drag/side) + moment conservation weight
SVD_ENERGY = 0.99            # Choose the smallest rank that reaches this cumulative energy.
PCA_MODE = "kpca"            # nonlinear RBF Kernel PCA
N_SELECT = 150              # K: K-Means clusters = training cases kept (None -> K = r; >= n_train -> all cases)
REFRESH_EVERY = 15
RAD_TUNE_EVERY = 30
RAD_PROBE_EPOCHS = 3
RAD_PROBE_TRIALS = 4
RAD_BLEND_UPDATE = 0.25
SEED = 0
WLS_M = 24                   # Seo & Mittal (2011) fluid-side quadratic (L=10) WLS stencil size
AHMED_TRAIN_VERTICES = 5000
AHMED_LOAD_VERTICES = 5000
LOSS_BALANCE_EVERY = 15     # update the loss weights on step 1, 15, 30, ...
LOSS_BALANCE_ALPHA = 0.1     # EMA rate for the loss weights
LOSS_BALANCE_MIN = 0.001     # smallest loss weight
LOSS_BALANCE_MAX = 0.5       # largest loss weight (only reported; the caps below are tighter)
loss_term_names = ["force", "moment", "neumann_bottom", "dirichlet_top"]
TARGET_RATIOS = {"force": 0.15, "moment": 0.10, "neumann_bottom": 0.05, "dirichlet_top": 0.05}
MAX_WEIGHTS = {"force": 0.25, "moment": 0.25, "neumann_bottom": 0.10, "dirichlet_top": 0.10}
lw = {                       # everything the loss-weight functions need to remember
    "weights": {"force": FM_WEIGHT, "moment": FM_WEIGHT, "neumann_bottom": BC_WEIGHT, "dirichlet_top": BC_WEIGHT},
    "step_count": 0,
    "weight_sums": {n: 0.0 for n in loss_term_names},
    "grad_sums": {},
    "grad_counts": {},
    "epoch_steps": 0,
    "history": [],
}

VAL_CHECKRATE = 5
STOP_PATIENCE = 10           # early stopping: 10 validation checks (50 epochs) without improvement
device = "cuda" if torch.cuda.is_available() else "cpu"

np.random.seed(SEED)
torch.manual_seed(SEED)
torch.backends.cuda.matmul.allow_tf32 = True

#%% recording errors
t_arr = np.arange(1, EPOCHS + 1)
tl_arr = np.full(EPOCHS, np.nan)
vl_arr = np.full(EPOCHS, np.nan)
lr_arr = np.full(EPOCHS, np.nan)

#%% load the tier-local inputs
dataset_name = "shapenet" if case == 1 else "ahmed"
out_dir = tier_dir / "results" / "final_final" / dataset_name
out_dir.mkdir(parents=True, exist_ok=True)
data_dir = tier_dir / "inputs" / "data"
filename = data_dir / ("car.pkl" if case == 1 else "ahmed.pkl")
data_sha = sha256_file(filename)
print(f"Loading {filename} (sha256: {data_sha[:12]}...) ...")
with open(filename, "rb") as f:
    data = pickle.load(f)
meta = data["meta"]

cases = ["train", "validation", "test"]
num_cases = [meta["n_train"], meta["n_validation"], meta["n_test"]]
for j, casen in enumerate(cases):
    if isinstance(data[casen], dict):
        data[casen] = [data[casen][i] for i in range(num_cases[j])]

#%% grid bounds and ShapeNet reference bandwidth
lo = np.array([meta["x_min"], meta["y_min"], meta["z_min"]], dtype=np.float32)
hi = np.array([meta["x_max"], meta["y_max"], meta["z_max"]], dtype=np.float32)
reference_sha256 = None
if use_half_box:
    # reference file with the ShapeNet Fourier modes and the dataset hash
    reference_path = tier_dir / "results" / "rockfish" / "experimental2" / "gino_case1_summary.json"
    if not reference_path.is_file():
        raise FileNotFoundError(f"Missing the ShapeNet reference file {reference_path}")
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    if reference["data_sha256"] != data_sha:
        raise ValueError("The ShapeNet reference file was made from a different car.pkl.")
    reference_rounds = {entry["start_epoch"]: entry["indices"] for entry in reference["case_selection_history"]}
    if sorted(reference_rounds) != list(range(1, BASE_EPOCHS + 1, REFRESH_EVERY)) or any(
        len(ids) != N_SELECT or len(set(ids)) != N_SELECT or any(i < 0 or i >= num_cases[0] for i in ids)
        for ids in reference_rounds.values()
    ):
        raise ValueError("The ShapeNet reference file does not have 150 cases per round.")
    reference_sha256 = sha256_file(reference_path)
    hi[0] = 0.5 * (lo[0] + hi[0])

grid_shape, fourier_modes = predict_iso_grid(data["train"], lo, hi, axis_multiple=1 if use_half_box else 4)
if use_half_box:
    # Hold the reference bandwidth fixed wherever the new axis lengths can support it.
    fourier_modes = tuple(min(m, n // 2 - 2) for m, n in zip(reference["fourier_modes"], grid_shape))
    print(f"Half-box Fourier modes: {fourier_modes} (reference {tuple(reference['fourier_modes'])})", flush=True)
nx, ny, nz = grid_shape

x = np.linspace(0.0, 1.0, nx, dtype=np.float32)
y = np.linspace(0.0, 1.0, ny, dtype=np.float32)
z = np.linspace(0.0, 1.0, nz, dtype=np.float32)
grid_xyz = np.stack(np.meshgrid(x, y, z, indexing="ij"), -1)        # (nx, ny, nz, 3)
grid_raw = (grid_xyz * (hi - lo) + lo).astype(np.float32)

#%% load or compute SHA-256 verified SDFs
# Write caches here so missing or damaged entries cannot change an earlier run.
cache_dir = out_dir / "cache"
if case == 2:
    cache_dir = cache_dir / "ahmed"
cache_tag = f"{data_sha[:12]}_{reference_sha256[:12]}" if use_half_box else data_sha[:12]
cache_name = f"sdf_case{case}_{nx}x{ny}x{nz}_{cache_tag}.npz"
load_or_compute_sdfs(data, cases, num_cases, grid_raw, cache_dir, cache_name)

#%% select 150 cases and rank the training pool by SDF
selected_ids, _, _, _, _, _ = select_cases_svd_kmeans(
    data["train"], energy_cutoff=SVD_ENERGY, n_select=N_SELECT, seed=SEED,
    save_path=out_dir / f"gino_case{case}_svd_kmeans.npz", pca_mode=PCA_MODE,
)
rank_clusters = 50
_, sdf_labels, svd_rank, svd_energy_retained, kmeans_clusters, sdf_distances = select_cases_svd_kmeans(
    data["train"], energy_cutoff=SVD_ENERGY, n_select=rank_clusters, seed=SEED, pca_mode=PCA_MODE,
)
sdf_ranks = cluster_centrality_ranks(sdf_labels, sdf_distances)
# no fixed anchor cases: every case can be redrawn after the first round
anchors = np.empty(0, dtype=np.int64)
selection_history = [{"start_epoch": 1, "indices": selected_ids}]

#%% load or build ShapeNet stencils and stream Ahmed stencils
wls_cache_name = f"wls_case{case}_{nx}x{ny}x{nz}_M{WLS_M}_K{num_cases[0]}_{cache_tag}.npz"
if case == 1:
    load_or_compute_wls(
        data, cases, num_cases, grid_xyz, lo, hi, cache_dir, wls_cache_name,
        M=WLS_M, device=device, fold_x=use_half_box,
    )
else:
    stencil_dir = cache_dir / Path(wls_cache_name).stem
    stencil_dir.mkdir(parents=True, exist_ok=True)

#%% lock normalization stats to the initial FINAL-style selection for all rounds
initial_cases = [data["train"][i] for i in selected_ids]
sdf_train = np.concatenate([c["sdf_raw"].ravel() for c in initial_cases])
sdf_mean, sdf_std = float(sdf_train.mean()), float(sdf_train.std())
del sdf_train

cp_train = np.concatenate([c["p_raw"] / (0.5 * max(float(c["velocity_raw"]), 1e-6) ** 2) for c in initial_cases])
cp_mean, cp_std = float(cp_train.mean()), float(cp_train.std())
del cp_train
print(f"SDF: mean={sdf_mean:.4f}, std={sdf_std:.4f} | Cp: mean={cp_mean:.4f}, std={cp_std:.4f}")

#%% preload ShapeNet and prepare host-side features for one-case Ahmed transfers
grid_coords_d = torch.from_numpy(grid_xyz).permute(3, 0, 1, 2).unsqueeze(0).to(device)  # (1, 3, nx, ny, nz)
feature_device = device if case == 1 else "cpu"
for j, casen in enumerate(cases):
    for i in range(num_cases[j]):
        car = data[casen][i]
        sdf_norm = ((car["sdf_raw"] - sdf_mean) / sdf_std).astype(np.float32)
        sdf_d = torch.from_numpy(sdf_norm)[None, None].to(feature_device)
        if case == 1:
            car["latent_in"] = torch.cat([sdf_d, grid_coords_d], dim=1)
            car["wls_idx_d"] = torch.from_numpy(car["wls_idx"].astype(np.int64)).to(device)
            car["wls_w_d"] = torch.from_numpy(car["wls_w"]).to(device)
        else:
            car["sdf_d"] = sdf_d
            car["stencil_path"] = stencil_dir / f"{casen}_{i}.npy"

        verts_unit = surface_queries(car["vertices_raw"], lo, hi, fold_x=use_half_box)
        area_vec, r_arm, normals, curvature = compute_surface_geometry(car["vertices_raw"], car["triangles"])
        if use_half_box:
            # Reflect decoder geometry only; force and moment still use the original mesh.
            normals[car["vertices_raw"][:, 0] > hi[0], 0] *= -1.0
        surface_features = np.column_stack((verts_unit, normals, curvature))
        q_dyn = 0.5 * max(float(car["velocity_raw"]), 1e-6) ** 2
        cp_norm = ((car["p_raw"] / q_dyn) - cp_mean) / cp_std

        car["q_dyn"] = q_dyn
        car["surface_d"] = torch.from_numpy(surface_features).to(feature_device)
        car["cp_d"] = torch.from_numpy(cp_norm.astype(np.float32)).to(feature_device)
        car["p_raw_d"] = torch.from_numpy(car["p_raw"].astype(np.float32)).to(feature_device)
        car["velocity_d"] = torch.tensor([float(car["velocity"])], dtype=torch.float32, device=feature_device)

        if casen == "train":
            car["area_vec_d"] = torch.from_numpy(area_vec).to(feature_device)
            car["r_arm_d"] = torch.from_numpy(r_arm).to(feature_device)
            if case == 2 and len(area_vec) > AHMED_TRAIN_VERTICES:
                area = np.linalg.norm(area_vec.astype(np.float64), axis=1)
                total_area = float(area.sum())
                if not np.isfinite(total_area) or total_area <= 0.0:
                    raise ValueError(f"Cannot sample loads for a mesh with invalid surface area: {car['id']}")
                car["load_probabilities"] = area / total_area
                traction = (car["p_raw"] / q_dyn)[:, None] * area_vec
                car["load_scales"] = (
                    float(np.linalg.norm(traction.sum(axis=0))),
                    float(np.linalg.norm(np.cross(r_arm, traction).sum(axis=0))),
                )
        elif casen == "test":
            car["area_vec"] = area_vec
            car["r_arm"] = r_arm

print(f"Prepared case tensors on {feature_device}.", flush=True)

def model_inputs(car, vertices=slice(None)):
    if case == 1:
        return car["latent_in"], car["surface_d"], car["wls_idx_d"], car["wls_w_d"], car["velocity_d"]

    path = car["stencil_path"]
    if not path.is_file():
        print(f"Computing Ahmed WLS stencil for {path.stem}", flush=True)
        idx, weights, _ = compute_wls_stencil(
            car["surface_d"].numpy()[:, :3], grid_xyz, car["sdf_raw"], M=WLS_M, device=device
        )
        temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        # Interleave indices and weights so a sampled row reads both from the same disk pages.
        packed = np.lib.format.open_memmap(
            temporary, mode="w+", dtype=[("index", np.int32), ("weight", np.float32)], shape=idx.shape
        )
        packed["index"] = idx
        packed["weight"] = weights
        packed.flush()
        del packed
        temporary.replace(path)

    stencil = np.load(path, mmap_mode="r")[vertices]
    idx = torch.from_numpy(stencil["index"].astype(np.int64)).to(device)
    weights = torch.from_numpy(np.ascontiguousarray(stencil["weight"])).to(device)
    latent = torch.cat((car["sdf_d"].to(device), grid_coords_d), dim=1)
    return latent, car["surface_d"][vertices].to(device), idx, weights, car["velocity_d"].to(device)

def train_one_epoch(model, optimizer, active_ids, epoch, round_weights, sampling_probabilities,
                    update_loss_weights=True):
    model.train()
    train_phys_err = 0.0

    for i in np.random.permutation(active_ids):
        car = data["train"][i]
        vertices = slice(None)
        n_verts = car["surface_d"].shape[0]
        if case == 2 and n_verts > AHMED_TRAIN_VERTICES:
            vertices = np.sort(np.random.choice(
                n_verts, AHMED_TRAIN_VERTICES, replace=False, p=sampling_probabilities.get(i)
            ))
        cp_target = car["cp_d"][vertices].to(device)
        if "load_probabilities" in car:
            load_rng = np.random.default_rng([SEED, epoch, int(i)])
            sample, rows, load_vertices, correction = sample_load_vertices(car, vertices, load_rng)
            pred_all, h_latent = model_forward(model, *model_inputs(car, sample))
            rows_d = torch.from_numpy(rows).to(device)
            pressure_count = len(vertices)
            pred = pred_all[rows_d[:pressure_count]]
            load_pred = pred_all[rows_d[pressure_count:]]
            load_target = car["cp_d"][load_vertices].to(device)
            delta_cp = (load_pred - load_target) * cp_std
            scaled_area = car["area_vec_d"][load_vertices] * torch.from_numpy(correction[:, None])
            traction_error = delta_cp[:, None] * scaled_area.to(device)
            force_error = traction_error.sum(dim=0)
            moment_error = torch.linalg.cross(car["r_arm_d"][load_vertices].to(device), traction_error, dim=1).sum(dim=0)
            force_scale, moment_scale = car["load_scales"]
            loss_f = force_error.norm() / (force_scale + 1e-12)
            loss_m = moment_error.norm() / (moment_scale + 1e-12)
        else:
            pred, h_latent = model_forward(model, *model_inputs(car, vertices))
            loss_f, loss_m = force_moment_components(
                pred * cp_std + cp_mean, cp_target * cp_std + cp_mean,
                car["area_vec_d"][vertices].to(device), car["r_arm_d"][vertices].to(device)
            )

        # 1. Use the current round's pressure weights when vertex RAD is enabled.
        weights = torch.from_numpy(round_weights[i][vertices]).to(device) if round_weights else None
        data_loss = L2_error(pred, cp_target, weights=weights)
        # 2. Soft vertical BC components (Neumann at bottom floor + Dirichlet at top sky)
        neumann_bottom, dirichlet_top = vertical_bc_components(h_latent, FLOOR_AXIS)

        aux_losses = {
            "force": loss_f,
            "moment": loss_m,
            "neumann_bottom": neumann_bottom,
            "dirichlet_top": dirichlet_top,
        }
        # Compare all loss gradients on the shared 3D latent tensor h_latent when grad_norm balancing is active.
        loss = total_loss(lw, data_loss, aux_losses, h_latent, update=update_loss_weights)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # Report training error in the same physical pressure units as validation.
        p_pred_raw = (pred.detach() * cp_std + cp_mean) * car["q_dyn"]
        train_phys_err += L2_error(p_pred_raw, car["p_raw_d"][vertices].to(device)).item()
    return train_phys_err


def vertex_weights_for(case_ids, residuals, saved):
    # Ahmed vertex RAD weights for these cases (each case is computed once and saved)
    for i in case_ids:
        if i not in saved:
            saved[i] = vertex_rad_weights(residuals[i], data["train"][i]["triangles"])
    # 1.0 + 1.0 * (w - 1.0) is kept exactly as in the original run, so the numbers match bit for bit
    return {i: 1.0 + 1.0 * (saved[i] - 1.0) for i in case_ids}

def restore_state(checkpoint, model, optimizer, scheduler):
    # go back to the saved model, optimizer, scheduler and random numbers
    checkpoint.seek(0)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    optimizer.zero_grad(set_to_none=True)
    scheduler.load_state_dict(state["scheduler"])
    np.random.set_state(state["numpy_rng"])
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"])

def tune_w_err(model, optimizer, scheduler, ranks, current_weights, epoch, residuals, saved_vertex_weights):
    # Optuna tries 4 values of w_err (the current one + 3 Sobol points), each for a few probe epochs,
    # from the same starting state; w_err then moves a quarter of the way toward the best one
    checkpoint = io.BytesIO()
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state() if device == "cuda" else None,
    }, checkpoint)

    def objective(trial):
        restore_state(checkpoint, model, optimizer, scheduler)
        w_err = trial.suggest_float("w_err", 0.0, 1.0)
        weights = np.array([1.0 - w_err, w_err])
        if trial.number == 0:
            weights = current_weights                  # trial 0 is the current value
        rng = np.random.default_rng(SEED * 1000 + epoch)
        trial_ids = draw_adaptive_cases(ranks @ weights, anchors, N_SELECT, rng)
        trial_weights = vertex_weights_for(trial_ids, residuals, saved_vertex_weights) if use_vertex_rad else {}
        setting = weights.tolist()
        trial.set_user_attr("rad_rank_weights", setting)
        print(f"Epoch {epoch}: Optuna trial {trial.number + 1}/{RAD_PROBE_TRIALS} "
              f"rad_rank_weights={setting} ({RAD_PROBE_EPOCHS} probe epochs)", flush=True)
        trial_probs = ahmed_sampling_probabilities(trial_weights) if case == 2 else {}
        for probe_epoch in range(epoch, epoch + RAD_PROBE_EPOCHS):
            train_one_epoch(model, optimizer, trial_ids, probe_epoch, trial_weights, trial_probs, update_loss_weights=False)
            scheduler.step()
        validation_errors = pressure_errors(data["validation"], model)
        if not np.isfinite(validation_errors).all():
            return float("nan")
        trial.set_user_attr("validation_p95_pct", float(np.percentile(validation_errors, 95)))
        return float(validation_errors.mean())

    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.QMCSampler(qmc_type="sobol", scramble=True, seed=SEED + epoch),
    )
    study.enqueue_trial({"w_err": float(current_weights[1])})
    try:
        study.optimize(objective, n_trials=RAD_PROBE_TRIALS)
    finally:
        restore_state(checkpoint, model, optimizer, scheduler)
        checkpoint.close()

    # pick the best finished trial (if the current value itself failed, keep it)
    trials = study.trials
    baseline = trials[0]
    completed = [t for t in trials if t.value is not None and np.isfinite(t.value)]
    completed_numbers = {t.number for t in completed}
    best = min(completed, key=lambda t: (t.value, t.number), default=baseline)
    winner = best if baseline.number in completed_numbers else baseline
    trial_log = []
    for t in trials:
        trial_log.append({
            "number": t.number,
            "rad_rank_weights": t.user_attrs["rad_rank_weights"],
            "validation_error_pct": float(t.value) if t.number in completed_numbers else None,
            "validation_p95_pct": t.user_attrs.get("validation_p95_pct"),
        })

    updated = current_weights + RAD_BLEND_UPDATE * (np.asarray(winner.user_attrs["rad_rank_weights"]) - current_weights)
    print(f"Epoch {epoch}: Optuna case RAD weights {current_weights.round(4).tolist()} -> "
          f"{updated.round(4).tolist()}", flush=True)
    return updated, trial_log


def save_round_vertex_weights(path, weights):
    tmp_path = path.with_suffix(".npz.tmp")
    with tmp_path.open("wb") as stream:
        np.savez(stream, **{str(i): values for i, values in weights.items()})
    tmp_path.replace(path)


#%% setup model & optimizer
model = make_model(
    n_modes=fourier_modes,
    hidden_channels=HIDDEN_CHANNELS,
    n_layers=N_LAYERS,
    dropout=DROPOUT,
    tfno_rank=TFNO_RANK,
).to(device)
projection = "surface_mlp_after_wls"
print(f"Model: decoder-only TFNO ({sum(p.numel() for p in model.parameters()):,} params, {projection})")

optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNRATE, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=STAGE1_EPOCHS, eta_min=1e-6)

#%% train on the active subset with a learning-rate restart
restart_epoch = STAGE1_EPOCHS + 1
restart_lr = RESTART_LR
best_error = float("inf")
best_epoch = 0
checks_without_improvement = 0
stage2_checks = 0
start_epoch = 1
elapsed_train_sec = 0.0
best_ckpt = out_dir / f"gino_case{case}_best.pt"
resume_ckpt = out_dir / f"gino_case{case}_resume.pt"
conv_path = out_dir / f"gino_case{case}_convergence.csv"

if resume_ckpt.exists():
    ckpt = torch.load(resume_ckpt, map_location=device, weights_only=False)
    if use_half_box and ckpt.get("reference_summary_sha256") != reference_sha256:
        raise ValueError("The ShapeNet reference file changed since this checkpoint was saved.")
    start_epoch = int(ckpt["epoch"]) + 1
    best_error = float(ckpt["best_error"])
    best_epoch = int(ckpt["best_epoch"])
    checks_without_improvement = int(ckpt["checks_without_improvement"])
    stage2_checks = int(ckpt.get("stage2_checks", 0))
    elapsed_train_sec = float(ckpt["elapsed_train_sec"])
    tl_arr[:ckpt["epoch"]] = ckpt["tl_arr"][:ckpt["epoch"]]
    vl_arr[:ckpt["epoch"]] = ckpt["vl_arr"][:ckpt["epoch"]]
    lr_arr[:ckpt["epoch"]] = ckpt["lr_arr"][:ckpt["epoch"]]
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    selection_history = ckpt["selection_history"]
    lw["weights"] = dict(ckpt["loss_weights"]["weights"])
    lw["step_count"] = int(ckpt["loss_weights"]["step_count"])
    lw["history"] = list(ckpt["loss_weights"]["history"])
    np.random.set_state(ckpt["numpy_rng"])
    torch.set_rng_state(ckpt["torch_rng"].cpu())
    if device == "cuda" and ckpt["cuda_rng"] is not None:
        torch.cuda.set_rng_state(ckpt["cuda_rng"].cpu())
    # Discard any convergence row written after the last complete checkpoint.
    lines = conv_path.read_text().splitlines(keepends=True)
    conv_path.write_text("".join(lines[:start_epoch]))
    print(f"Resuming from {resume_ckpt.name} at epoch {start_epoch}/{EPOCHS} (best={best_error:.3f}% @ ep {best_epoch})", flush=True)
else:
    conv_path.write_text("epoch,train_error_percent,val_error_percent,learning_rate,epoch_seconds\n")

if device == "cuda":
    torch.cuda.synchronize()
t_train_start = time.perf_counter()
epoch = start_epoch - 1
active_ids = selection_history[-1]["indices"]
default_rank_weights = [0.5, 0.5]
rad_rank_weights = np.asarray(selection_history[-1].get("rad_rank_weights", default_rank_weights))
seen_ids = {i for round_info in selection_history for i in round_info["indices"]}
round_weights = {}
weights_file = selection_history[-1].get("vertex_weights_file")
if weights_file:
    with np.load(out_dir / weights_file) as saved_weights:
        round_weights = {i: saved_weights[str(i)] for i in active_ids}
sampling_probabilities = ahmed_sampling_probabilities(round_weights)

for epoch in range(start_epoch, EPOCHS + 1):
    if epoch > 1 and (epoch - 1) % STAGE1_EPOCHS == 0:
        restart_epoch = epoch
        restart_lr = RESTART_LR if epoch <= BASE_EPOCHS else EXTENSION_LR
    if epoch == restart_epoch:
        cycle_epochs = STAGE1_EPOCHS
        print(f"Epoch {epoch}: restarting at LR {restart_lr:g} from epoch {best_epoch} validation-best weights", flush=True)
        model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=False))
        optimizer = torch.optim.AdamW(model.parameters(), lr=restart_lr, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cycle_epochs, eta_min=1e-6)
        # Reset patience at the first restart. Later cycles carry the counter forward.
        if epoch == STAGE1_EPOCHS + 1:
            checks_without_improvement = 0

    refresh_cases = epoch > 1 and (epoch - 1) % REFRESH_EVERY == 0
    if refresh_cases:
        print(f"Epoch {epoch}: scoring {num_cases[0]} training cases for {PCA_MODE.upper()} SDF + surface-error RAD", flush=True)
        residuals = [] if use_vertex_rad else None
        errors = pressure_errors(data["train"], model, vertex_residuals=residuals)
        if not np.isfinite(errors).all():
            raise RuntimeError("Nonfinite pressure residual in the training pool during case selection.")
        error_ranks = (rankdata(errors) - 0.5) / len(errors)
        ranks = np.column_stack((sdf_ranks, error_ranks))
        tuning_trials = None
        tune_case = (epoch - 1) % RAD_TUNE_EVERY == 0
        saved_vertex_weights = {}         # Optuna and the final draw reuse the same smoothed residuals
        if tune_case:
            rad_rank_weights, tuning_trials = tune_w_err(
                model, optimizer, scheduler, ranks, rad_rank_weights, epoch, residuals, saved_vertex_weights,
            )
        scores = ranks @ rad_rank_weights
        rng = np.random.default_rng(SEED * 1000 + epoch)
        active_ids = draw_adaptive_cases(scores, anchors, N_SELECT, rng).tolist()
        seen_ids.update(active_ids)
        round_info = {
            "start_epoch": epoch,
            "indices": active_ids,
            "pseudo_pressure_svd_rank": None,
            "pseudo_pressure_svd_energy_retained": None,
            "pool_mean_error_pct": float(errors.mean()),
            "selected_mean_error_pct": float(errors[active_ids].mean()),
            "selected_mean_sdf_rank": float(sdf_ranks[active_ids].mean()),
            "selected_mean_pseudo_pressure_rank": None,
            "selected_mean_surface_error_rank": float(error_ranks[active_ids].mean()),
            "selected_mean_combined_score": float(scores[active_ids].mean()),
            "rad_rank_weights": rad_rank_weights.tolist(),
            "optuna_trials": tuning_trials,
        }
        if use_vertex_rad:
            round_weights = vertex_weights_for(active_ids, residuals, saved_vertex_weights)
            sampling_probabilities = ahmed_sampling_probabilities(round_weights)
            round_info["vertex_rad_strength"] = 1.0
            if round_weights:
                weights_path = out_dir / f"case{case}_vertex_weights_epoch{epoch:03d}.npz"
                save_round_vertex_weights(weights_path, round_weights)
                round_info["vertex_weights_file"] = weights_path.name
            del saved_vertex_weights, residuals
        selection_history.append(round_info)
        print(f"Epoch {epoch}: drew {len(active_ids)} ranked RAD cases "
              f"(mean score {scores[active_ids].mean():.3f}, pool {scores.mean():.3f})", flush=True)
    t0 = time.perf_counter()
    val_error_ep = np.nan
    train_phys_err = train_one_epoch(
        model, optimizer, active_ids, epoch, round_weights, sampling_probabilities,
    )

    scheduler.step()
    end_epoch_loss_weights(lw, epoch)
    tl_arr[epoch - 1] = 100.0 * train_phys_err / len(active_ids)
    lr_arr[epoch - 1] = optimizer.param_groups[0]["lr"]
    lambda_status = " | lambdas: " + " ".join(f"{k}={lw['weights'][k]:.4f}" for k in loss_term_names)
    print(f"Epoch {epoch:03d} | Train raw p: {tl_arr[epoch - 1]:.3f}% | "
          f"lr {lr_arr[epoch - 1]:.1e} | {time.perf_counter() - t0:.2f} s{lambda_status}", flush=True)

    if epoch % VAL_CHECKRATE == 0 or epoch == EPOCHS:
        val_error_ep = float(pressure_errors(data["validation"], model).mean())
        vl_arr[epoch - 1] = val_error_ep
        if epoch > STAGE1_EPOCHS:
            stage2_checks += 1
        print(f"Epoch {epoch:03d} | Validation raw p: {val_error_ep:.3f}%", flush=True)
        if np.isfinite(val_error_ep) and val_error_ep < best_error:
            best_error = val_error_ep
            best_epoch = epoch
            checks_without_improvement = 0
            torch.save(model.state_dict(), best_ckpt)
            print("  -> NEW BEST MODEL", flush=True)
        else:
            checks_without_improvement += 1

    epoch_seconds = time.perf_counter() - t0
    with conv_path.open("a") as cf:
        cf.write(f"{epoch},{tl_arr[epoch - 1]:.8f},{val_error_ep:.8f},{lr_arr[epoch - 1]:.8e},{epoch_seconds:.6f}\n")

    # Save rolling resume checkpoint (atomic rename so an interruption mid-save cannot corrupt it)
    tmp_resume = out_dir / f"gino_case{case}_resume.pt.tmp"
    torch.save({
        "epoch": epoch,
        "best_error": best_error,
        "best_epoch": best_epoch,
        "checks_without_improvement": checks_without_improvement,
        "stage2_checks": stage2_checks,
        "elapsed_train_sec": elapsed_train_sec + (time.perf_counter() - t_train_start),
        "tl_arr": tl_arr,
        "vl_arr": vl_arr,
        "lr_arr": lr_arr,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "selection_history": selection_history,
        "loss_weights": {"weights": dict(lw["weights"]), "step_count": lw["step_count"], "history": list(lw["history"])},
        "reference_summary_sha256": reference_sha256,
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state() if device == "cuda" else None,
    }, tmp_resume)
    tmp_resume.replace(resume_ckpt)

    if (STAGE1_EPOCHS < epoch < EPOCHS
            and checks_without_improvement >= STOP_PATIENCE):
        print(f"Early stopping at epoch {epoch} ({stage2_checks} Stage-2 validation checks, "
              f"{checks_without_improvement} without improvement).", flush=True)
        break

if device == "cuda":
    torch.cuda.synchronize()
total_train_sec = elapsed_train_sec + (time.perf_counter() - t_train_start)
(out_dir / f"gino_case{case}_training_time.txt").write_text(f"{total_train_sec:.6f}\n", encoding="utf-8")
print(f"Training time: {total_train_sec:.2f} s ({total_train_sec/60:.2f} min)", flush=True)
t_arr, tl_arr, vl_arr, lr_arr = t_arr[:epoch], tl_arr[:epoch], vl_arr[:epoch], lr_arr[:epoch]

#%% test the best model (always evaluated on RAW pressure!) & save all metrics + predictions
model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=False))
best_subset = next(info["indices"] for info in reversed(selection_history) if info["start_epoch"] <= best_epoch)
train_error = float(pressure_errors((data["train"][i] for i in best_subset), model).mean())
val_error = float(pressure_errors(data["validation"], model).mean())

model.eval()
test_rows = []
test_preds_dict = {}
with torch.no_grad():
    for i in range(num_cases[2]):
        car = data["test"][i]
        inputs = model_inputs(car)
        if device == "cuda":
            torch.cuda.synchronize()
        t_inf = time.perf_counter()
        pred_norm, _ = model_forward(model, *inputs)
        if device == "cuda":
            torch.cuda.synchronize()
        infer_ms = 1000.0 * (time.perf_counter() - t_inf)

        p_pred = ((pred_norm * cp_std + cp_mean) * car["q_dyn"]).cpu().numpy().astype(np.float32)
        p_true = car["p_raw"].astype(np.float32)
        diff = p_pred - p_true
        rel_l2 = 100.0 * float(np.linalg.norm(diff) / (np.linalg.norm(p_true) + 1e-12))
        mae = float(np.abs(diff).mean())
        rmse = float(np.sqrt((diff ** 2).mean()))

        area_vec, r_arm = car["area_vec"], car["r_arm"]
        f_pred = (p_pred[:, None] * area_vec).sum(axis=0)
        f_true = (p_true[:, None] * area_vec).sum(axis=0)
        m_pred = np.cross(r_arm, p_pred[:, None] * area_vec).sum(axis=0)
        m_true = np.cross(r_arm, p_true[:, None] * area_vec).sum(axis=0)
        f_err = 100.0 * float(np.linalg.norm(f_pred - f_true) / (np.linalg.norm(f_true) + 1e-12))
        m_err = 100.0 * float(np.linalg.norm(m_pred - m_true) / (np.linalg.norm(m_true) + 1e-12))

        test_rows.append({
            "index": i,
            "id": str(car["id"]),
            "velocity_raw": float(car["velocity_raw"]),
            "n_vertices": int(len(p_true)),
            "rel_l2_pct": rel_l2,
            "mae": mae,
            "rmse": rmse,
            "fx_true": float(f_true[0]), "fy_true": float(f_true[1]), "fz_true": float(f_true[2]),
            "fx_pred": float(f_pred[0]), "fy_pred": float(f_pred[1]), "fz_pred": float(f_pred[2]),
            "mx_true": float(m_true[0]), "my_true": float(m_true[1]), "mz_true": float(m_true[2]),
            "mx_pred": float(m_pred[0]), "my_pred": float(m_pred[1]), "mz_pred": float(m_pred[2]),
            "force_rel_l2_pct": f_err,
            "moment_rel_l2_pct": m_err,
            "infer_ms": infer_ms,
        })
        test_preds_dict[f"p_pred_{i}"] = p_pred
        test_preds_dict[f"p_true_{i}"] = p_true

errs = np.array([r["rel_l2_pct"] for r in test_rows], dtype=np.float64)
test_error = float(errs.mean())
print(f"best model, raw pressure:  train {train_error:.2f}%  |  validation {val_error:.2f}%  |  test {test_error:.2f}%")
print(f"test stats: mean={errs.mean():.2f}%  median={np.median(errs):.2f}%  std={errs.std():.2f}%  "
      f"p95={np.percentile(errs, 95):.2f}%  min={errs.min():.2f}%  max={errs.max():.2f}%")

# Save per-case test metrics CSV
csv_path = out_dir / f"gino_case{case}_test_metrics.csv"
with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(test_rows[0].keys()))
    writer.writeheader()
    writer.writerows(test_rows)

# Save all raw test predictions (.npz) so any downstream plot/metric can be computed locally
np.savez_compressed(out_dir / f"gino_case{case}_test_preds.npz", **test_preds_dict)

# Save full run summary JSON
def r2_score(yt, yp):
    yt, yp = np.asarray(yt, dtype=np.float64), np.asarray(yp, dtype=np.float64)
    return float(1.0 - np.sum((yt - yp) ** 2) / (np.sum((yt - yt.mean()) ** 2) + 1e-12))

summary = {
    "case": case,
    "experiment": 10,
    "vertex_rad": use_vertex_rad,
    "dataset": filename.name,
    "data_sha256": data_sha,
    "trainer_sha256": sha256_file(Path(__file__)),
    "grid_shape": [int(nx), int(ny), int(nz)],
    "grid_extent": "left_half" if use_half_box else "full_box",
    "grid_bounds": {"min": lo.tolist(), "max": hi.tolist()},
    "reference_summary_sha256": reference_sha256,
    "fourier_modes": [int(m) for m in fourier_modes],
    "pressure_projection": projection,
    "surface_features": ["x", "y", "z", "normal_x", "normal_y", "normal_z", "curvature_proxy"],
    "n_params": int(sum(p.numel() for p in model.parameters())),
    "n_train_original": int(meta["n_train"]),
    "n_train_selected": len(selected_ids),
    "n_train_unique_seen": len(seen_ids),
    "case_refresh_interval": REFRESH_EVERY,
    "train_vertex_budget": AHMED_TRAIN_VERTICES if case == 2 else None,
    "load_sampling": "independent_area_weighted" if case == 2 else "pressure_vertices",
    "load_sample_draws": AHMED_LOAD_VERTICES if case == 2 else None,
    "mirror_loss_weight": 0.0,
    "loss_weight_balancer": {
        "mode": "grad_norm",
        "term_names": list(loss_term_names),
        "target_ratios": dict(TARGET_RATIOS),
        "min_weight": LOSS_BALANCE_MIN,
        "max_weight": LOSS_BALANCE_MAX,
        "max_weights": dict(MAX_WEIGHTS),
        "ema_alpha": LOSS_BALANCE_ALPHA,
        "update_every": LOSS_BALANCE_EVERY,
        "final_weights": {k: float(v) for k, v in lw["weights"].items()},
    },
    "loss_weight_history": lw["history"],
    "anchor_train_indices": anchors.tolist(),
    "best_epoch_train_indices": best_subset,
    "case_selection_history": selection_history,
    "pca_mode": PCA_MODE,
    "svd_rank": svd_rank,
    "svd_energy_target": SVD_ENERGY,
    "svd_energy_retained": svd_energy_retained,
    "kmeans_clusters": kmeans_clusters,
    "n_validation": int(num_cases[1]),
    "n_test": int(num_cases[2]),
    "selected_train_indices": [int(x) for x in selected_ids],
    "epochs_run": int(epoch),
    "continuation": None,
    "best_epoch": int(best_epoch),
    "total_train_sec": float(total_train_sec),
    "avg_infer_ms": float(np.mean([r["infer_ms"] for r in test_rows])),
    "train_error_pct": float(train_error),
    "val_error_pct": float(val_error),
    "test_error_mean_pct": float(errs.mean()),
    "test_error_median_pct": float(np.median(errs)),
    "test_error_std_pct": float(errs.std()),
    "test_error_p95_pct": float(np.percentile(errs, 95)),
    "test_error_min_pct": float(errs.min()),
    "test_error_max_pct": float(errs.max()),
    "force_rel_l2_mean_pct": float(np.mean([r["force_rel_l2_pct"] for r in test_rows])),
    "moment_rel_l2_mean_pct": float(np.mean([r["moment_rel_l2_pct"] for r in test_rows])),
    "r2_fx": r2_score([r["fx_true"] for r in test_rows], [r["fx_pred"] for r in test_rows]),
    "r2_fy": r2_score([r["fy_true"] for r in test_rows], [r["fy_pred"] for r in test_rows]),
    "r2_fz": r2_score([r["fz_true"] for r in test_rows], [r["fz_pred"] for r in test_rows]),
}
print(f"timing: total_train={total_train_sec/60:.2f} min ({total_train_sec/max(epoch,1):.2f} s/epoch) | "
      f"best_epoch={best_epoch}/{epoch} | avg_infer={summary['avg_infer_ms']:.2f} ms/case")
print(f"aero: force_err={summary['force_rel_l2_mean_pct']:.2f}% | moment_err={summary['moment_rel_l2_mean_pct']:.2f}% | "
      f"R2(Fx,Fy,Fz)=({summary['r2_fx']:.4f}, {summary['r2_fy']:.4f}, {summary['r2_fz']:.4f})")
print(f"Saved metrics -> {csv_path.name}, gino_case{case}_test_preds.npz, gino_case{case}_summary.json")

#%% save VTKs (1 train + best, median, and worst test cases)
order = np.argsort(errs)
i_train = int(np.random.choice(best_subset))
i_best = int(order[0])
i_med = int(order[len(order) // 2])
i_worst = int(order[-1])
save_vtk("train", i_train, model, out_dir / f"case{case}_train_{i_train}.vtk")
save_vtk("test", i_best, model, out_dir / f"case{case}_test_best_{i_best}.vtk")
save_vtk("test", i_med, model, out_dir / f"case{case}_test_median_{i_med}.vtk")
save_vtk("test", i_worst, model, out_dir / f"case{case}_test_worst_{i_worst}.vtk")

#%% save loss history & final train / validation / test losses
np.savetxt(
    out_dir / f"gino_case{case}_loss.dat",
    np.column_stack([t_arr, tl_arr, vl_arr, lr_arr]),
    header=(
        f"optimizer AdamW\n"
        f"final_best_raw_pressure_error(%): train={train_error:.4f} validation={val_error:.4f} test={test_error:.4f}\n"
        f"epoch train_loss(%) validation_error(%) learning_rate"
    ),
    fmt=["%d", "%.6e", "%.6e", "%.3e"],
)
with open(out_dir / f"gino_case{case}_final_losses.dat", "w") as f:
    f.write("split rel_l2_error_pct\n")
    f.write(f"train {train_error:.6f}\n")
    f.write(f"validation {val_error:.6f}\n")
    f.write(f"test {test_error:.6f}\n")
    f.write(f"test_median {float(np.median(errs)):.6f}\n")
    f.write(f"test_std {float(errs.std()):.6f}\n")
    f.write(f"test_p95 {float(np.percentile(errs, 95)):.6f}\n")

#%% plot loss history (AIAA paper style)
plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "axes.linewidth": 0.8,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
})

checked = ~np.isnan(vl_arr)
fig, ax = plt.subplots(figsize=(4.4, 3.6))

# Mark the second cosine schedule.
if t_arr[-1] > STAGE1_EPOCHS:
    ax.axvspan(STAGE1_EPOCHS, t_arr[-1], color="#e6e6e6", alpha=0.55, zorder=0, label="LR restart")

ax.plot(t_arr, tl_arr, "-", color="#0072BD", lw=1.4, label="Train")
ax.plot(
    t_arr[checked], vl_arr[checked], "-o",
    color="#D95319", lw=1.4, ms=3.5, mfc="white", mew=1.0,
    label="Validation",
)
ax.axhline(best_error, color="black", ls="--", lw=0.9, alpha=0.75, label=f"Best Val ({best_error:.2f}%)")

ax.set_yscale("log")
ax.set_yticks([5, 10, 20, 50])
ax.yaxis.set_major_formatter(ScalarFormatter())
ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_xlim(0, t_arr[-1])
ax.set_xticks(np.arange(0, t_arr[-1] + 1, 20))

ax.tick_params(axis="both", which="major", length=4.0, width=0.75, labelsize=10)
ax.tick_params(axis="both", which="minor", length=2.2, width=0.6)
ax.grid(True, which="major", color="#d0d0d0", lw=0.5)
ax.grid(True, which="minor", color="#ebebeb", lw=0.35)

ax.set_xlabel("Epoch", fontsize=13)
ax.set_ylabel(r"Relative $L_2$ Error (%)", fontsize=13)

leg = ax.legend(loc="upper right", fontsize=8.5, frameon=True, fancybox=False, edgecolor="black", framealpha=1.0)
leg.get_frame().set_linewidth(0.7)

fig.tight_layout()
fig.savefig(out_dir / f"gino_case{case}_loss.png", dpi=600, bbox_inches="tight")
fig.savefig(out_dir / f"gino_case{case}_loss.pdf", bbox_inches="tight")
plt.close(fig)

summary_path = out_dir / f"gino_case{case}_summary.json"
tmp_summary = summary_path.with_suffix(".json.tmp")
tmp_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
tmp_summary.replace(summary_path)
resume_ckpt.unlink(missing_ok=True)
