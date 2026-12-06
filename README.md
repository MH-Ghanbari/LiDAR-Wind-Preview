# LiDAR Wind Preview

**Joint probabilistic arrival-time reconstruction for rotor-effective wind speed (REWS)**  
IEA Wind Task 52 · SummerGames 2026 · Task 1  
Mohammad Hossein Ramezan Ghanbari — M.Sc. Computer Science, Kiel University

Private research review; not a competition submission.

## Quick start

Extract the project, place the authorized `DataSummerGames2026.mat` in `data/`, and open a terminal in the project directory. The original data is not distributed with this package.

```bash
python -m pip install -r requirements.txt
python run_model.py data/DataSummerGames2026.mat
python evaluate.py data/DataSummerGames2026.mat
```

Prediction writes `output/candidate.npz` with the `v_0L` array (864,000 samples at 20 Hz for the original record). Evaluation reads the rotor reference separately. The model requires no trained weights or prior experiment outputs.

Original repository: https://github.com/IEAWindTask52/LidarAssistedControl/tree/SummerGames2026

## Project layout

```text
LiDAR_Wind_Preview/
├── run_model.py          # Prediction entry point
├── evaluate.py           # Independent scoring
├── requirements.txt
├── lidar_model/
│   ├── model.py           # Prediction pipeline
│   ├── data.py            # Measurement preparation
│   ├── geometry.py        # Geometry and constants
│   ├── transport.py       # Local speed and travel times
│   ├── arrival.py         # Joint beam pooling and arrival reconstruction
│   ├── fusion.py          # Frequency fusion and robust state estimation
│   └── metrics.py         # Coherence and SDES
├── data/                 # Original dataset (place here)
├── output/               # Generated predictions
├── results/              # Historical metrics and coherence comparison
└── docs/                 # Technical note
```

## Historical performance on the supplied 12-hour record

| Method | SDES [D] | RMSE [m/s] |
| --- | ---: | ---: |
| Reproduced LDP_v3 baseline | 1.738428 | 1.0764 |
| Joint probabilistic arrival | 1.149844746922341 | 0.644789975212374 |

SDES reduction vs reproduced baseline: 33.86%. Lower SDES is better. The model is a deterministic, physics-informed signal-processing estimator. It does not use a neural network.

The retained modular implementation was run by the project author on the original competition dataset on Windows; the historical SDES and RMSE were reproduced to the displayed precision and the tested prefix error was zero (reported console output, 6 December 2026). This presentation package changes formatting, names and documentation only in the numerical modules. See `docs/technical_note.md` for method, provenance, AI assistance and limitations.

The current implementation is a causal batch replay, not an official streaming plug-in. Performance on independent data has not been established.
