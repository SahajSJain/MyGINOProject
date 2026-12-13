"""Demonstrate fluid-side grid-to-surface reconstruction on a unit sphere."""

import numpy as np


def relative_error_percent(predicted, reference):
    return 100 * np.linalg.norm(predicted - reference) / np.linalg.norm(reference)


def sphere_queries(count):
    # Fibonacci spacing gives a deterministic spread without clustering at the poles.
    index = np.arange(count)
    z = 1 - 2 * (index + 0.5) / count
    phase = np.pi * (3 - np.sqrt(5)) * index
    radius = np.sqrt(1 - z**2)
    return np.column_stack((radius * np.cos(phase), radius * np.sin(phase), z))


def reconstruct(points, fields, query):
    offsets = points - query
    distances = np.linalg.norm(offsets, axis=1)
    nearest = np.argsort(distances)[:24]
    # Centering the fit at the query makes the constant term the prediction.
    local = offsets[nearest] / distances[nearest[-1]]
    design = np.column_stack((np.ones(len(nearest)), local))
    sqrt_weights = 1 / np.sqrt(0.1 + distances[nearest] / distances[nearest[-1]])
    coefficients, _, rank, _ = np.linalg.lstsq(
        design * sqrt_weights[:, None],
        fields[nearest] * sqrt_weights[:, None],
        rcond=None,
    )
    if rank != design.shape[1]:
        raise RuntimeError("Fluid stencil cannot identify an affine field.")
    return coefficients[0], fields[nearest[0]]


def analytic_fields(points):
    x, y, z = points.T
    affine = 1.0 + 0.65 * x - 0.25 * y + 0.1 * z
    pressure = affine + 0.25 * x * y - 0.15 * z**2
    return np.column_stack((affine, pressure))


def main():
    axis = np.linspace(-1.5, 1.5, 19)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    # The unit-sphere SDF is positive outdoors, so only fluid nodes enter the fit.
    fluid = grid[np.linalg.norm(grid, axis=1) > 1]
    surface = sphere_queries(96)
    truth = analytic_fields(surface)
    fields = analytic_fields(fluid)
    wls, nearest = map(np.stack, zip(*(reconstruct(fluid, fields, point) for point in surface)))
    np.testing.assert_allclose(wls[:, 0], truth[:, 0], rtol=0, atol=1e-12)
    wls_error = relative_error_percent(wls[:, 1], truth[:, 1])
    nearest_error = relative_error_percent(nearest[:, 1], truth[:, 1])
    if wls_error >= nearest_error:
        raise RuntimeError("Expected WLS to beat nearest neighbor on this smooth field.")
    print(f"Synthetic sphere: {len(surface)} surface queries and {len(fluid)} fluid grid points")
    print("Affine reconstruction: passed (absolute tolerance 1e-12)")
    print(f"Analytic pressure relative L2: WLS {wls_error:.3f}% | nearest neighbor {nearest_error:.3f}%")


if __name__ == "__main__":
    main()
