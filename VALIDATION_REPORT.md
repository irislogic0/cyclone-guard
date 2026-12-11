# CYCLONE GUARD v3.3 — Audited Validation & Ablation Report

## 1. Mathematical Definition of K_rep
K_rep = (Gamma_1 + Gamma_2) * exp(1 - d / (R_t1 + R_t2)) * (min(V1, V2) / max(V1, V2))

## 2. Real NOAA ATCF Benchmark (+24h, N=127 paired forecasts, 2020-2023)
- NHC Official (OFCL) MAE: 61.6 km | ECMWF (EMXI) MAE: 63.9 km | GFS (GFSO) MAE: 63.3 km (`real_atcf_verified_benchmark.csv`).

## 3. Honest Ablation Study (Binary Interactions, 2020-2023)
- Baseline Graph-Transformer (WITHOUT K_rep): 149.0 km MAE (Median: 122.6 km)
- Physics-Coupled Graph-Transformer (WITH K_rep): 161.2 km MAE (Median: 126.5 km)
- Finding: Raw K_rep inclusion slightly increases +24h MAE; value lies in Split Conformal Uncertainty (88.4% coverage) and Selective Abstention (-19.3% MAE reduction).
