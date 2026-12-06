"""Local wind speed, historical transport uncertainty and induction-adjusted travel times."""
import numpy as np
from numba import njit
from .geometry import X, Z

@njit(cache=True)
def sections(u, beam, t, max_age, complete):
    """Store latest accepted sample per beam and gate. Emit only on a fresh sample.
    Timestamp is the mean acquisition time; release timestamp remains current event.
    """
    values = np.zeros((4, 10))
    stamps = np.full((4, 10), -1000000000.0)
    y = np.full(u.shape, np.nan)
    ts = np.zeros(u.shape)
    age = np.zeros(u.shape)
    speed = np.full(len(u), 18.0)
    for i in range(len(u)):
        b = int(beam[i]) - 1
        if b < 0 or b >= 4:
            continue
        for g in range(10):
            if np.isfinite(u[i, g]):
                values[b, g] = u[i, g]
                stamps[b, g] = t[i]
        total = 0.0
        count = 0
        for b0 in range(4):
            for g in range(10):
                if t[i] - stamps[b0, g] <= max_age:
                    total += values[b0, g]
                    count += 1
        if count:
            speed[i] = min(35.0, max(8.0, total / count))
        elif i:
            speed[i] = speed[i - 1]
        for g in range(10):
            if not np.isfinite(u[i, g]):
                continue
            v = 0.0
            s = 0.0
            c = 0
            for b0 in range(4):
                if t[i] - stamps[b0, g] <= max_age:
                    v += values[b0, g]
                    s += stamps[b0, g]
                    c += 1
            if c >= complete:
                y[i, g] = v / c
                ts[i, g] = s / c
                age[i, g] = t[i] - s / c
    return (y, ts, age, speed)

@njit(cache=True)
def height_states(u, b, t):
    """Track recent upper/lower beam pairs and estimate vertical wind shear."""
    vals = np.zeros((4, 10))
    stamps = np.full((4, 10), -1000000000.0)
    y = np.full((len(u), 2, 10), np.nan)
    ts = np.zeros_like(y)
    age = np.zeros_like(y)
    snap = np.full_like(y, np.nan)
    slope = np.zeros(len(u))
    grad = 0.0
    for i in range(len(u)):
        bb = int(b[i]) - 1
        if bb < 0 or bb >= 4:
            continue
        for g in range(10):
            if np.isfinite(u[i, g]):
                vals[bb, g] = u[i, g]
                stamps[bb, g] = t[i]
        for h in range(2):
            for g in range(10):
                j = 2 * h
                if t[i] - stamps[j, g] <= 3 and t[i] - stamps[j + 1, g] <= 3:
                    snap[i, h, g] = (vals[j, g] + vals[j + 1, g]) / 2
                    if bb // 2 == h and np.isfinite(u[i, g]):
                        y[i, h, g] = snap[i, h, g]
                        ts[i, h, g] = (stamps[j, g] + stamps[j + 1, g]) / 2
                        age[i, h, g] = t[i] - ts[i, h, g]
        num = 0.0
        den = 0.0
        for g in range(10):
            if np.isfinite(snap[i, 0, g]) and np.isfinite(snap[i, 1, g]):
                num += 2 * Z[g] * (snap[i, 0, g] - snap[i, 1, g])
                den += (2 * Z[g]) ** 2
        if den > 0:
            a = 1 - np.exp(-0.25 / 60.0)
            grad = (1 - a) * grad + a * min(0.1, max(-0.1, num / den))
        slope[i] = grad
    return (y, ts, age, snap, slope)

@njit(cache=True)
def beam_speeds(u, b, t, volume, slope):
    """Recent spatial snapshot of each beam, shrunk toward common speed."""
    values = np.zeros((4, 10))
    stamps = np.full((4, 10), -1000000000.0)
    local = np.empty(len(t))
    shear = np.empty(len(t))
    for i in range(len(t)):
        bb = int(b[i]) - 1
        for g in range(10):
            if np.isfinite(u[i, g]):
                values[bb, g] = u[i, g]
                stamps[bb, g] = t[i]
        total = 0.0
        weight = 0.0
        for g in range(10):
            age = t[i] - stamps[bb, g]
            if age <= 3:
                w = np.exp(-age / 2)
                total += w * values[bb, g]
                weight += w
        base = volume[i] - 4.1 * slope[i]
        local[i] = 0.65 * base + 0.35 * (total / weight if weight else base)
        shear[i] = base + (1 if bb < 2 else -1) * np.mean(Z) * slope[i]
    return (local, shear)

def local_speed(u, b, et):
    """Estimate local transport speed from recent spatial profiles and vertical shear."""
    *_, vol = sections(u, b, et, 3.0, 4)
    *_, slope = height_states(u, b, et)
    local, _ = beam_speeds(u, b, et, vol, slope)
    return local

@njit(cache=True)
def transport(u, b, t, x, local):
    """Estimate transport-factor moments by matching successive same-beam spatial profiles."""
    n = len(t)
    scales = np.array([0.8, 0.9, 1.0, 1.1, 1.2])
    error = np.full((4, 5), 0.5)
    last = np.full((4, 10), np.nan)
    stamp = np.full(4, -1000000000.0)
    trend = np.zeros((4, 10))
    mean = np.ones(n)
    std = np.full(n, 0.1)
    correction = np.zeros_like(u)
    updates = 0
    for i in range(n):
        bb = b[i] - 1
        gap = t[i] - stamp[bb]
        speed = local[i]
        # Compare the current profile against the previous scan of the same beam.
        if 0.6 <= gap <= 3.0:
            for k in range(5):
                ss = 0.0
                count = 0
                for g in range(10):
                    pos = x[g] + speed * scales[k] * gap
                    j = np.searchsorted(x, pos) - 1
                    if j < 0 or j >= 9 or (not np.isfinite(u[i, g])) or (not np.isfinite(last[bb, j])) or (not np.isfinite(last[bb, j + 1])):
                        continue
                    f = (pos - x[j]) / (x[j + 1] - x[j])
                    old = (1 - f) * last[bb, j] + f * last[bb, j + 1]
                    ss += min(4.0, (u[i, g] - old) ** 2)
                    count += 1
                if count >= 3:
                    error[bb, k] += 0.035 * (ss / count - error[bb, k])
                    updates += 1
        # Combine smoothed matching errors with a prior centered on unit speed.
        prob = np.exp(-error[bb] / 0.35 - 0.5 * ((scales - 1.0) / 0.12) ** 2)
        prob /= prob.sum()
        m = np.sum(prob * scales)
        mean[i] = m
        std[i] = np.sqrt(np.sum(prob * (scales - m) ** 2))
        for g in range(10):
            trend[bb, g] *= 0.93
            if 0.6 <= gap <= 3.0:
                pos = x[g] + speed * m * gap
                j = np.searchsorted(x, pos) - 1
                if j >= 0 and j < 9 and np.isfinite(u[i, g]) and np.isfinite(last[bb, j]) and np.isfinite(last[bb, j + 1]):
                    f = (pos - x[j]) / (x[j + 1] - x[j])
                    old = (1 - f) * last[bb, j] + f * last[bb, j + 1]
                    rate = min(0.4, max(-0.4, (u[i, g] - old) / gap))
                    trend[bb, g] += 0.07 * rate
            correction[i, g] = trend[bb, g]
        last[bb] = u[i]
        stamp[bb] = t[i]
    return (mean, std, correction, updates)

def travel_fixed(speed):
    """Integrate reciprocal speed over distance using a fixed induction profile."""
    pos = np.r_[0.0, X]
    a = 0.15
    shape = np.exp(-pos / 63.0)
    vel = np.clip(speed, 5, 40)[:, None] * (1 - a * shape) / (1 - a * np.exp(-X / 63.0).mean())
    # Trapezoidal integration of inverse speed gives travel time.
    inv = 1 / np.clip(vel, 5, 40)
    return np.cumsum(np.diff(pos)[None, :] * (inv[:, 1:] + inv[:, :-1]) / 2, axis=1)
