"""Spectral coherence and SDES evaluation; independent of the predictor."""
import numpy as np
from scipy.signal import coherence
from scipy.signal.windows import hamming
from .geometry import D, NFFT

def official_score(y, x, dt, mean_wind):
    """Return wave number, magnitude-squared coherence and historical SDES in rotor diameters."""
    f, c = coherence(y - y.mean(), x - x.mean(), fs=1 / dt, window=hamming(NFFT), noverlap=NFFT // 2, nfft=NFFT, detrend=False)
    k = 2 * np.pi * f / mean_wind
    ups = np.flatnonzero(np.diff(c) > 0)
    idx = np.arange(ups[0] + 1 if len(ups) else len(c))
    score = np.nan
    if np.min(c[idx]) <= 0.5 < np.max(c[idx]):
        khalf = np.interp(0.5, c[idx][::-1], k[idx][::-1])
        score = 2 * np.pi / khalf / D
    return (k, c, score)
