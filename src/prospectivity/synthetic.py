"""Synthetic sedimentary basin with geophysical covariates and clustered discoveries."""
import numpy as np
from scipy import ndimage


def _field(rng, n, sigma):
    f = ndimage.gaussian_filter(rng.normal(size=(n, n)), sigma)
    return (f - f.mean()) / f.std()


def make_basin(n=150, seed=0, cellsize_km=1.0):
    """Return dict of covariate grids, discovery mask and the hidden 'true' probability.

    Covariates: bouguer gravity, total magnetic intensity, depth-to-basement,
    heat flow, distance-to-fault (km), plus 'noise' layers with no real signal
    (spatially smooth noise is exactly what fools random CV)."""
    rng = np.random.default_rng(seed)
    faults = np.zeros((n, n), bool)
    for _ in range(5):
        r0, c0 = rng.integers(0, n, 2); ang = rng.uniform(0, np.pi)
        t = np.arange(-n, n)
        rr = (r0 + t * np.sin(ang)).astype(int); cc = (c0 + t * np.cos(ang)).astype(int)
        ok = (rr >= 0) & (rr < n) & (cc >= 0) & (cc < n)
        faults[rr[ok], cc[ok]] = True
    dist_fault = ndimage.distance_transform_edt(~faults) * cellsize_km
    depth = _field(rng, n, n / 6)
    cov = {
        # thick low-density sediments produce Bouguer gravity lows
        "gravity": -0.6 * depth + 0.8 * _field(rng, n, n / 10),
        "magnetic": _field(rng, n, n / 25),
        "basin_depth": depth,
        "heat_flow": _field(rng, n, n / 8),
        "dist_fault_km": dist_fault,
        "noise_smooth_1": _field(rng, n, n / 8),
        "noise_smooth_2": _field(rng, n, n / 12),
    }
    logit = (-4.0 + 1.2 * cov["basin_depth"] - 0.9 * cov["gravity"] + 0.6 * cov["heat_flow"]
             - 0.35 * dist_fault + 1.0 * (cov["basin_depth"] > 0.5) * (dist_fault < 3))
    p = 1 / (1 + np.exp(-logit))
    # Discoveries cluster into fields/plays: seed points, then grow each into a
    # small irregular cluster (this spatial clustering is what makes random CV leak).
    seeds = rng.random((n, n)) < 0.15 * p
    grown = ndimage.binary_dilation(seeds, iterations=2)
    deposits = grown & (rng.random((n, n)) < 0.5)
    yy, xx = np.mgrid[:n, :n] * cellsize_km
    return {"covariates": cov, "deposits": deposits, "p_true": p,
            "coords": np.column_stack([xx.ravel(), yy.ravel()])}
