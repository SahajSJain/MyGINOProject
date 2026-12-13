# Fluid-side WLS demo

Run `python demo/wls_surface.py` after installing `requirements.txt`. The script builds a Cartesian grid around a unit sphere, filters out solid-side nodes using its signed distance, and evaluates a manufactured pressure field on 96 surface points.

For each query it fits a distance-weighted affine polynomial using 24 fluid nodes. The polynomial is centered at the query, so its intercept is the reconstructed value. A least-squares solve preserves affine fields to floating-point accuracy. The script checks that property and compares the curved analytic pressure field to nearest-neighbor sampling.

The research model applies cached, predominantly quadratic stencils to learned TFNO channels before the decoder MLP. The demo isolates interpolation and uses an analytic field to provide exact reference values.
