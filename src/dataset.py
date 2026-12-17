"""Synthetic liquefaction case-history generator.

IMPORTANT HONESTY NOTE: this dataset is SYNTHETIC. No field case histories
were collected. Cases are sampled from Bangladesh-like alluvial-soil ranges
(shallow groundwater, loose-to-medium sand, moderate-to-strong shaking) and
labelled by the Seed-Idriss simplified procedure with lognormal scatter,
mimicking the spread seen in real case-history databases. The ML model
therefore learns to reproduce the physics boundary smoothly - it is a
screening/teaching tool, NOT a substitute for site investigation or for
models trained on real case histories (e.g. Boulanger & Idriss database).
"""
import numpy as np
from physics import factor_of_safety

FEATURES = ["amax_g", "mw", "depth_m", "gw_depth_m", "n160cs", "fines_pct"]


def generate(n=4000, seed=42):
    rng = np.random.default_rng(seed)
    amax = rng.uniform(0.05, 0.45, n)          # PGA, g (BD seismic zones)
    mw = rng.uniform(5.5, 8.0, n)              # earthquake magnitude
    depth = rng.uniform(1.5, 15.0, n)          # layer depth, m
    gw = rng.uniform(0.5, 4.0, n)              # groundwater depth, m (shallow in BD)
    gw = np.minimum(gw, depth - 0.3)           # layer below water table
    n160cs = rng.uniform(3, 35, n)             # corrected SPT blow count
    fines = rng.uniform(0, 40, n)              # fines content, %
    X = np.column_stack([amax, mw, depth, gw, n160cs, fines])
    fs = np.array([factor_of_safety(a, d, g, m, nn)
                   for a, m, d, g, nn in zip(amax, mw, depth, gw, n160cs)])
    # lognormal scatter around the deterministic boundary (sigma=0.25 in ln FS)
    fs_scattered = fs * np.exp(rng.normal(0, 0.25, n))
    y = (fs_scattered < 1.0).astype(int)
    return X, y, fs
