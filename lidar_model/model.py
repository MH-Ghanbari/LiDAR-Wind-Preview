"""Predict rotor-effective wind speed using the joint probabilistic arrival estimator."""
import numpy as np
from .geometry import X
from .transport import local_speed, transport
from .arrival import pooled, quadrature, reconstruct

def predict(u, b, et, t):
    """Return one REWS estimate per output timestamp using only LiDAR observations."""
    local = local_speed(u, b, et)
    m, sd, _, _ = transport(u, b, et, X, local)
    # Three-point moment-matching weights; pooling adjusts the transport moments.
    p = np.tile([1 / 6, 2 / 3, 1 / 6], (len(et), 1))
    mm, ss = pooled(u, b, et, m, sd)
    return reconstruct(u, b, et, local, t, quadrature(mm, ss), p, 0.4)
