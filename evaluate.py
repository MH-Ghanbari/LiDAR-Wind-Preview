"""Evaluate saved REWS estimates against the rotor reference."""

import argparse
from pathlib import Path

import h5py
import numpy as np

from lidar_model.metrics import official_score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Original HDF5 MAT dataset")
    parser.add_argument("--candidate", type=Path, default=Path("output/candidate.npz"))
    args = parser.parse_args()

    # Reference data is read here only, after predictions have been saved.
    with h5py.File(args.dataset, "r") as dataset:
        reference = np.asarray(dataset["v_0"]).squeeze()
    with np.load(args.candidate) as candidate:
        estimates = candidate["v_0L"]

    if estimates.shape != reference.shape or not np.isfinite(estimates).all():
        raise ValueError("Candidate and reference must have matching shapes and finite predictions.")

    # Historical competition record: 20 Hz, 12 hours; final sample excluded.
    periods = [("Full record", slice(0, -1))]
    if len(reference) == 864000:
        periods.extend([
            ("First 6 hours", slice(0, 432000)),
            ("Last 6 hours", slice(432000, -1)),
        ])
    for name, interval in periods:
        y = reference[interval]
        x = estimates[interval]
        if len(y) < 2048:
            continue
        mean_wind = reference.mean() if name == "Full record" else y.mean()
        _, _, sdes = official_score(y, x, 0.05, mean_wind)
        rmse = np.sqrt(np.mean((y - x) ** 2))
        print(f"{name}: SDES = {sdes:.15f} D | RMSE = {rmse:.15f} m/s")


if __name__ == "__main__":
    main()
