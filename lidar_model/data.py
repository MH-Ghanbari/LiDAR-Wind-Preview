"""Read LiDAR measurements and prepare acquisition events. The rotor reference is not read."""
import numpy as np
import h5py
from .geometry import ANGLE

def load_inputs(path):
    """Read the four LiDAR input channels from the HDF5 MAT file."""
    with h5py.File(path, 'r') as f:
        return (np.asarray(f['time']).squeeze(), np.asarray(f['lineOfSightWindSpeed']).T, np.asarray(f['isValid']).T.astype(bool), np.asarray(f['beamID']).squeeze())

def prepare(path):
    """Extract beam-switch events, mask invalid values and project LOS velocities onto the axial direction."""
    t, l, v, b = load_inputs(path)
    t = t - t[0]
    # Each beam transition marks a new acquisition event.
    ev = np.flatnonzero(np.r_[True, b[1:] != b[:-1]])
    et = t[ev]
    eb = b[ev].astype(np.int64)
    u = np.where(v[ev] & np.isfinite(l[ev]), l[ev] / np.cos(np.deg2rad(ANGLE)), np.nan)
    return (u, eb, et, t)
