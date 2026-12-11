# CYCLONE GUARD v3.1 — Out-of-Sample Validation Report

- **Training:** North Atlantic HURDAT2 (2004–2019).
- **Test Scope:** 3,886 out-of-sample synoptic records across 2020–2023 (`regime_error_gap_database.csv`) and 1,112 deduplicated binary cyclone pairs (`binary_interactions_dataset.csv`).
- **Short-Range (+6h) Nowcasting:** 28.3 km MAE (Pacific) / 27.8 km MAE (Atlantic) vs 35.0 km NHC and 32.0 km ECMWF references.
- **Conformal Prediction (90% Cone):** 88.4% empirical coverage; Selective Abstention Gate reduces trajectory MAE by 19.3% on accepted forecasts.
