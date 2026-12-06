"""Reliability-weighted beam pooling and probabilistic arrival-time reconstruction."""
import numpy as np
from numba import njit
from .transport import travel_fixed
from .fusion import fuse

@njit(cache=True)
def pooled(u, b, t, m, sd):
    """Pool transport-factor means and variances using beam validity and acquisition freshness."""
    means = np.ones(4)
    variances = np.full(4, 0.107 ** 2)
    reliability = np.full(4, 0.65)
    stamps = np.full(4, -1000000000.0)
    out = m.copy()
    spread = sd.copy()
    for i in range(len(t)):
        bb = b[i] - 1
        valid = np.isfinite(u[i]).sum() / 10.0
        reliability[bb] = 0.98 * reliability[bb] + 0.02 * valid
        means[bb] = m[i]
        variances[bb] = sd[i] ** 2
        stamps[bb] = t[i]
        # Older and less reliable beam estimates contribute less.
        w = reliability * np.exp(-np.minimum(100.0, t[i] - stamps) / 3.0)
        mu = np.sum(w * means) / max(w.sum(), 1e-10)
        vv = np.sum(w * (variances + (means - mu) ** 2)) / max(w.sum(), 1e-10)
        # Shrink an unreliable beam toward the pooled transport estimate.
        lam = 0.6 * (1 - reliability[bb])
        out[i] = (1 - lam) * m[i] + lam * mu
        spread[i] = np.sqrt((1 - lam) * sd[i] ** 2 + lam * vv + lam * (1 - lam) * (m[i] - mu) ** 2)
    return (out, spread)

def quadrature(m, sd):
    """Approximate transport uncertainty with three bounded speed hypotheses."""
    return np.clip(m[:, None] + np.sqrt(3) * sd[:, None] * np.array([-1.0, 0.0, 1.0]), 0.75, 1.25)

@njit(cache=True)
def mixture_channel(ac, arr, vals, probs, width, grid):
    """Reconstruct one beam/range channel on the rotor-time grid using causal Gaussian weights."""
    n = len(grid)
    num = np.zeros(n)
    den = np.zeros(n)
    nearest = np.full(n, 1000000.0)
    for i in range(len(ac)):
        for k in range(arr.shape[1]):
            a = arr[i, k]
            s = width[i]
            p = probs[i, k]
            rad = min(3.0, max(1.25, 2.5 * s))
            # An observation cannot influence times before its acquisition.
            lo = np.searchsorted(grid, max(ac[i], a - rad))
            hi = np.searchsorted(grid, a + rad, 'right')
            for j in range(lo, hi):
                d = a - grid[j]
                w = p * np.exp(-0.5 * (d / s) ** 2) / s
                num[j] += w * vals[i]
                den[j] += w
                nearest[j] = min(nearest[j], abs(d))
    z = np.full(n, np.nan, np.float32)
    age = np.zeros(n, np.float32)
    for j in range(n):
        if den[j] >= 0.035:
            z[j] = num[j] / den[j]
            age[j] = max(0.0, nearest[j] - 0.25)
    return (z, age)

def reconstruct(u, b, et, local, t, factors, probs, width):
    """Align all beam/range channels under the three arrival hypotheses and fuse them."""
    z = np.full((len(t), 4, 10), np.nan, np.float32)
    age = np.zeros_like(z)
    # Integrate travel time separately for each speed hypothesis.
    trs = np.stack([travel_fixed(local * factors[:, k]) for k in range(factors.shape[1])], axis=2)
    for bb in range(1, 5):
        for g in range(10):
            ok = (b == bb) & np.isfinite(u[:, g])
            ac = et[ok]
            arr = ac[:, None] + trs[ok, g, :]
            z[:, bb - 1, g], age[:, bb - 1, g] = mixture_channel(ac, arr, u[ok, g], probs[ok], np.full(len(ac), width), t)
    return fuse(z, age, t, et, local)
