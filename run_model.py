"""Estimate rotor-effective wind speed from LiDAR measurements."""

import argparse
from pathlib import Path

import numpy as np

from lidar_model.data import prepare
from lidar_model.model import predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Original HDF5 MAT dataset")
    parser.add_argument("--output", type=Path, default=Path("output/candidate.npz"))
    args = parser.parse_args()

    wind, beams, event_times, timestamps = prepare(args.dataset)
    estimates = predict(wind, beams, event_times, timestamps)
    if estimates.shape != timestamps.shape or not np.isfinite(estimates).all():
        raise RuntimeError("The model produced an invalid prediction array.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, v_0L=estimates)
    print(f"REWS prediction saved: {args.output}")
    print(f"Samples: {len(estimates):,}")


if __name__ == "__main__":
    main()
