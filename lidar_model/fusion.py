"""Causal frequency-dependent fusion and robust quadrant-state estimation."""
import numpy as np
from numba import njit
from .geometry import X

@njit(cache=True)
def bank(z, age, x, dt, adaptive, speed, adaptive_cut):
    """Complementary causal 3-band IIR bank per beam/gate, equal quadrants.
    Reliability = past band disagreement (EMA), with bounded influence."""
    n = len(z)
    out = np.empty((n, 4, 3))
    last = np.full((4, 3), 0.0)
    last[:, 0] = 18.0
    slow = np.full((4, 10), 18.0)
    mid = slow.copy()
    initialized = np.zeros((4, 10), np.bool_)
    err = np.full((4, 10, 3), 0.2)
    bands = np.zeros((4, 10, 3))
    scales = np.array([180.0, 100.0, 45.0])
    alpha = 1 - np.exp(-2 * np.pi * np.array([0.035, 0.13]) * dt)
    ae = 1 - np.exp(-dt / 30.0)
    # Shorter distance scales reduce the influence of remote high-frequency data.
    wg = np.exp(-(x - x[0]).reshape(10, 1) / scales.reshape(1, 3))
    smooth = 18.5
    for i in range(n):
        smooth += (1 - np.exp(-dt / 30.0)) * (speed[i] - smooth)
        if adaptive_cut:
            scale = min(1.5, max(0.65, smooth / 18.5))
            alpha = 1 - np.exp(-2 * np.pi * np.array([0.035, 0.13]) * dt * scale)
        for b in range(4):
            for g in range(10):
                v = z[i, b, g]
                if not np.isfinite(v):
                    continue
                if not initialized[b, g]:
                    slow[b, g] = v
                    mid[b, g] = v
                    initialized[b, g] = True
                slow[b, g] += alpha[0] * (v - slow[b, g])
                mid[b, g] += alpha[1] * (v - mid[b, g])
                bands[b, g, 0] = slow[b, g]
                bands[b, g, 1] = mid[b, g] - slow[b, g]
                bands[b, g, 2] = v - mid[b, g]
            for k in range(3):
                total = 0.0
                sw = 0.0
                for g in range(10):
                    if not np.isfinite(z[i, b, g]):
                        continue
                    w = wg[g, k] * np.exp(-age[i, b, g] / 1.5)
                    if adaptive:
                        w *= min(2.0, max(0.5, 1.0 / np.sqrt(0.25 + err[b, g, k])))
                    total += w * bands[b, g, k]
                    sw += w
                if sw > 0:
                    last[b, k] = total / sw
                    for g in range(10):
                        if np.isfinite(z[i, b, g]):
                            delta = bands[b, g, k] - last[b, k]
                            err[b, g, k] = (1 - ae) * err[b, g, k] + ae * min(25.0, delta * delta)
        out[i] = last
    return out

def equal(z):
    """Average the three reconstructed frequency bands over four equally weighted quadrants."""
    return z.sum(axis=(1, 2)) / 4

@njit(cache=True)
def robust_state(z, age, x, dt):
    """Four coupled quadrant level/trend states, robust 40-channel observations."""
    n = len(z)
    out = np.empty(n)
    state = np.full(4, 18.0)
    vel = np.zeros(4)
    var = np.full((4, 10), 0.5)
    initialized = np.zeros(4, np.bool_)
    gw = np.exp(-(x - x[0]) / 100.0)
    skip = max(1, round(0.25 / dt))
    h = skip * dt
    for i in range(n):
        if i % skip == 0:
            avg = state.mean()
            for b in range(4):
                old = state[b]
                p = old + h * vel[b] + 0.015 * (avg - old)
                s = 0.0
                sw = 0.0
                for g in range(10):
                    y = z[i, b, g]
                    if not np.isfinite(y):
                        continue
                    w = gw[g] * np.exp(-age[i, b, g] / 1.5) / np.sqrt(0.2 + var[b, g])
                    r = y - p
                    if initialized[b]:
                        w *= min(1.0, 1.5 * np.sqrt(0.2 + var[b, g]) / max(abs(r), 1e-09))
                    s += w * y
                    sw += w
                    var[b, g] = 0.99 * var[b, g] + 0.01 * min(9.0, r * r)
                if sw > 0:
                    obs = s / sw
                    if not initialized[b]:
                        state[b] = obs
                        initialized[b] = True
                    else:
                        e = obs - p
                        state[b] = p + 0.7 * e
                        vel[b] = min(1.5, max(-1.5, 0.75 * vel[b] + 0.12 * e / h))
                else:
                    state[b] = p
                    vel[b] *= 0.85
        out[i] = (state + i % skip * dt * vel).mean()
    return out

def fuse(z, a, grid, et, local):
    """Average the frequency-bank and robust-state estimates on the output time grid."""
    dt = float(round(grid[1] - grid[0], 6))
    spd = local[np.maximum(0, np.searchsorted(et, grid, 'right') - 1)]
    # Equal contribution from the frequency bank and robust state estimator.
    return 0.5 * (equal(bank(z, a, X, dt, True, spd, True)) + robust_state(z, a, X, dt))
