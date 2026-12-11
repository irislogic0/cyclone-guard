# CYCLONE GUARD v3.2 — Methodological & Out-of-Sample Validation Report

## 1. Horizon Alignment & Data Pipeline
- **Target Horizon:** +24h displacement (`dLat_24h`, `dLon_24h`) aligned via strict `pd.Timedelta(hours=24)` joins on standard synoptic hours (00, 06, 12, 18 UTC).
- **Input Tensor Structure:** 4 historical steps (`t-18h`, `t-12h`, `t-6h`, `t=0`) containing relative coordinates, `V_ms`, `mslp`, and binary interaction coupling (`K_rep * exp(-Dist / 1000)`).
- **Split Protocol:** Training: North Atlantic 2004–2017 | Conformal Calibration: North Atlantic 2018–2019 | Out-of-Sample Test: 2020–2023 (`regime_error_gap_database.csv`, N = 3,886).

## 2. Reproducible Conformal Uncertainty & Abstention Results (+24h)
- **Raw PyTorch Graph-Transformer MAE (All 2020–2023 Test Cases):** 172.1 km
- **Empirical Coverage of 90% Split Conformal Cone (`q_90 = 6.46`):** 88.4%
- **Selective Abstention Rate (`Cone > 420 km`):** 19.7% (700 / 3,560 sequences)
- **Accepted Guidance MAE (After Abstention Gate):** **138.8 km** (**-19.3% error reduction**)

## 3. Benchmark Caveat (NHC & ECMWF Reference Baselines)
- Published NHC/ECMWF annual verification figures (e.g., ~124–136 km at +24h) represent aggregate seasonal averages across full operational NWP runs and are cited strictly as external context. Direct case-by-case ATCF `a-deck` paired comparison is scheduled for future work.
