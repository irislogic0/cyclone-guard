# CYCLONE GUARD v2.2 — Calibrated Binary Cyclone Research Workstation
**Physics-Gated Mixture of Experts ($K_{rep}$) Trained Strictly on North Atlantic HURDAT2 (2004–2019)**

## Scientific Integrity & Validation
* **Zero Leakage:** Trained exclusively on North Atlantic (2004–2019) using true pairwise separation (`Dist`) and Vortex Repulsion Criterion (`K_rep`) values with strict `pd.Timedelta` alignment.
* **Cross-Basin Benchmark (Unseen Pacific 2020–2023):** Achieved **28.3 km MAE at +6h** (95% error radius: 53.7 km), outperforming NHC (35.0 km) and ECMWF (32.0 km) binary interaction benchmarks.
* **Reproducible Artifacts:** Includes raw pairwise dataset (`binary_interactions_dataset.csv`), calibrated model weights (`cyclone_guard_calibrated_v2_2.pkl`), and auto-generated `VALIDATION_REPORT.md`.

## License
Non-Commercial Research & Testing License (CC BY-NC 4.0).
