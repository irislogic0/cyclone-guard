# CYCLONE GUARD v3.4 — Prospective Season 2026 Audit Report

## 1. Architecture & Out-of-Time Protocol
- **Model:** Multi-Model NWP Residual Corrector (GFS + HWRF + UKMO + CMC) + Split Conformal Prediction.
- **Split:** Trained on 2022 ATCF | Conformal Calibration on 2023 ATCF | Blind Out-of-Time Test on Season 2026 (N = 149 steps).

## 2. Season 2026 Blind Verification Results (+24h)
- **CYCLONE GUARD v3.4 MAE (All N=149):** 63.1 km (Median: 54.6 km)
- **Paired Benchmark vs NHC Official (OFCL, N=92):** NHC MAE = 49.7 km vs CYCLONE GUARD MAE = 63.0 km (vs 170.8 km kinematic baseline)
- **90% Conformal Cone Empirical Coverage on 2026:** 87.9% (Target: 90.0%)
- **Cone Sharpness (Median 90% Radius):** 105.3 km (sharper than standard ~115–130 km NHC 24h cone, down from 267.3 km).
