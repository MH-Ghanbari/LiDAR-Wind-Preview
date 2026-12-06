# Technical note — probabilistic LiDAR wind preview

Mohammad Hossein Ramezan Ghanbari · Kiel University  
SummerGames 2026, Task 1 · Private exploratory research review

## Method

1. Extract acquisition events from beam transitions, mask invalid observations, and project the line-of-sight velocities onto the axial direction under the approximate axial-flow assumption.
2. Estimate local wind speed and transport-factor moments from historical spatial profiles of each beam.
3. Maintain each beam's latest transport-factor mean, variance, validity EMA and timestamp. Pool the moments using validity and exponential freshness (3 s), shrinking less reliable beam estimates toward the pooled mean. This is heuristic reliability-based pooling, not a fully calibrated Bayesian posterior.
4. Construct three speed hypotheses using mean ± sqrt(3) times standard deviation and the central mean (weights 1/6, 2/3, 1/6; factors clipped to 0.75–1.25). Integrate travel time using a fixed approximate induction profile. Reconstruct the 40 beam/gate channels on the rotor-time grid using Gaussian kernels of width 0.40 s; no measurement contributes before it is acquired.
5. Average frequency-dependent fusion and robust quadrant-state estimation equally to obtain REWS.

## Historical results and interpretation

The supplied 12-hour record produced 864,000 finite estimates at 20 Hz. Historical scoring excludes the final sample. The reproduced baseline SDES is 1.738428 D; the retained estimator achieves 1.1498447469223414 D, a 33.86% reduction. The Photon-Confetti MD-LDP presentation reports 1.155 D; this numerical comparison is not an independently validated head-to-head rerun. The improvement over the previous unpooled probabilistic mixture (1.149891 D) is small. A paired block bootstrap (500 replicates; 438 valid pairs) for pooled minus unpooled SDES yielded an empirical 95% interval of [-0.000316, +0.000079] D, which includes zero. RMSE increased slightly relative to the unpooled estimator.

Historical prefix tests matched complete predictions exactly at the tested cuts. The project author also reported an exact displayed-metric reproduction and zero tested prefix error on the original dataset on Windows on 6 December 2026. These tests are evidence of causality, not exhaustive proof. The data were repeatedly used for model selection, so the results are exploratory and generalization has not been established. The implementation is a causal batch replay; official per-timestep interface integration remains outstanding.

## Provenance and AI assistance

This is the retained joint probabilistic arrival estimator from the earlier research archive, reorganized for presentation. Numerical operations are unchanged; the original experiment archive remains separate. `results/` contains historical scores and the original coherence comparison plot, not newly computed results. The original competition data and historical prediction time series are not distributed here.

OpenAI ChatGPT (GPT-6.2) was used extensively for idea generation, Python code generation and revision, experiment execution and analysis, and preparation of the research documentation. Code and documentation are substantially AI-assisted/generated. Human review and independent validation are needed before any submission. The candidate itself is not a neural network or generative AI model.

References: SummerGames 2026 challenge description (31 July 2026), Task 1 and AI guidelines; Photon-Confetti, “How to Achieve a Wind Preview Quality with a Smallest Detectable Eddy Size Below 1.2 D,” slides 9–10; SummerGames2026 GitHub repository.
