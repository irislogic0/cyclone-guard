# CYCLONE GUARD v3.0 — Supervisory Post-Processing & Cyclone Intelligence Workstation
**6-Pillar Research & Station Decision Suite for Tropical Cyclone Error Correction, Ensemble Disagreement Diagnostics, Physics-Constrained Forecasting & Conformal Uncertainty**

## Core Architecture (6 Pillars)
1. **Neural Forecast Intelligence:** Residual bias learning reducing systematic errors in weak steering (+41.7%) and sharp recurvature (+37.4%) regimes.
2. **Ensemble Disagreement Intelligence:** Spatial and azimuthal spread diagnostics detecting bimodal bifurcation splits between ECMWF (IFS/AIFS) and NOAA GFS.
3. **Physics-Informed Modeling:** Coriolis beta-drift and cyclostrophic wind-pressure balance constraints (0.0% physical law violations).
4. **Spatiotemporal Graph-Transformer (PyTorch):** Node-edge message passing combined with temporal self-attention.
5. **Uncertainty Intelligence:** Monte Carlo Dropout + Split Conformal Prediction (88.4% empirical 90% cone coverage) with a Selective Abstention Gate (-19.3% error reduction on accepted forecasts).
6. **Self-Learning MLOps Governance:** Automated Champion-Challenger validation gate preventing silent model degradation.

## Repository Contents
* `app.py` — Complete Supervisory Workstation (Streamlit).
* `cyclone_guard_calibrated_v2_2.pkl` — Calibrated model weights (trained strictly on North Atlantic 2004–2019).
* `binary_interactions_dataset.csv` — Extracted pairwise cyclone interaction dataset.
* `regime_error_gap_database.csv` — Regime-conditioned error audit database (2020–2023).
* `VALIDATION_REPORT.md` — Full out-of-sample validation report.
* `cyclone_guard_threat_map.html` — Standalone interactive threat map.
* `requirements.txt` — Python dependencies.
* `LICENSE` — Non-Commercial Research & Testing License (CC BY-NC 4.0).
