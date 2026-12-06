"""LiDAR geometry, rotor diameter and spectral analysis constants."""
import numpy as np
ANGLE = 19.176
RANGES = np.array([50, 65, 80, 100, 115, 130, 145, 160, 175, 200.0])
X = RANGES * np.cos(np.deg2rad(ANGLE)) - 3.1
Z = RANGES * np.sin(np.deg2rad(12.5))
D = 126
NFFT = 2048
