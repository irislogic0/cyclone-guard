# CYCLONE GUARD — Unified Scientific Validation & Audit Report

## 1. Strict Out-of-Time Experimental Protocol (Zero Data Leakage)
* Training Split: 2016–2021 ATCF Best Track & Multi-Model NWP (GFS, HWRF, UKMO, CMC)
* Split Conformal Calibration Split: 2022–2023 ($q_{0.90} = 2.2244$, runtime cone gate $= 190.2 	ext{ km}$)
* Strict Out-of-Time Test Split: 2024–2026 (425 total archive storms across AL & EP)
* Basin-Specific Spread Gates (85th percentile calibrated on 2022–2023): AL = 72.2 km, EP = 69.6 km

## 2. Multi-Horizon Benchmark & Operational Baselines (2024–2026 Out-of-Time)
| Horizon   |    N |   Storms |   Raw_MAE |   CG_MAE |   Delta_km | Cluster_CI95    |   p_val |   Cov_90% |   Cone_km |   OFCL |   HCCA |   IVCN |   CLP5 |
|:----------|-----:|---------:|----------:|---------:|-----------:|:----------------|--------:|----------:|----------:|-------:|-------:|-------:|-------:|
| +12h      | 2076 |       96 |     43.67 |    43.46 |      -0.21 | [-0.78, +0.45]  |  0.0334 |      87.8 |      70.5 |  38.02 |  40.91 |    nan |  78.02 |
| +24h      | 1963 |       95 |     64.6  |    62.83 |      -1.77 | [-2.92, -0.67]  |  0      |      89.9 |     118.4 |  57.21 |  60.46 |    nan | 161.31 |
| +48h      | 1679 |       92 |    113.71 |   110.99 |      -2.72 | [-5.59, -0.08]  |  0      |      89.6 |     215.4 |  93.07 |  99.25 |    nan | 350.01 |
| +72h      | 1368 |       79 |    168.41 |   174.79 |       6.38 | [+1.46, +11.13] |  0      |      90.4 |     374.7 | 138.85 | 146.99 |    nan | 525.76 |

## 3. Basin-Stratified Performance (+24h, AL vs EP)
| Basin   |    N |   Calib_P85_km |   Abstain_% |   Raw_MAE |   CG_MAE |   HiSpread_Raw |   HiSpread_CG |   Cov_90% |
|:--------|-----:|---------------:|------------:|----------:|---------:|---------------:|--------------:|----------:|
| AL      |  723 |           72.2 |         9.5 |     63.41 |    60.35 |          96.5  |         93.76 |      90.9 |
| EP      | 1240 |           69.6 |        12.7 |     65.3  |    64.28 |          99.08 |         98.82 |      89.3 |

## 4. Architecture Ablation Study (+24h)
| Architecture                             |   MAE_24h_km |
|:-----------------------------------------|-------------:|
| 1. Raw Multi-Model NWP Consensus         |        64.6  |
| 2. SpatiotemporalGraphTransformer (Deep) |        63.71 |
| 3. CYCLONE GUARD Production (L2 Ridge)   |        62.83 |
