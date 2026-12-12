# MODEL CARD — CYCLONE GUARD v4.0

## 1. Architecture & Calibration
* **Track Post-Processor:** L2-regularized Ridge residual regression (`alpha=10.0`) predicting coordinate offsets relative to unweighted multi-model NWP consensus.
* **Uncertainty Layer:** Heteroscedastic Split Conformal Prediction (`alpha=0.10`, `q_90 = 2.2244` at `+24h`) providing finite-sample 90% coverage guarantees (`89.9%` empirical coverage on `2024–2026`, `N = 1,963`).
* **Abstention Gate:** Basin-stratified 85th-percentile spread gates (`AL: 72.2 km`, `EP: 69.6 km`) paired with conformal cone radius bounds (`190.2 km`).
* **Rapid Intensification (`+24h >= 30 kt`):** L2 logistic classifier combining synoptic state with GOES-16 IR deep-convection metrics (`ROC-AUC: 0.549`, `Brier: 0.0853`).

## 2. Intended Use & Known Failure Modes
* **Operational Window:** Validated for `+12h`, `+24h`, and `+48h` horizons (`-1.77 km` MAE at `+24h`, `-2.72 km` at `+48h`, `p < 0.0001`).
* **Known Limitation (`+72h`):** Performance degrades beyond `+48h` (`+6.38 km` at `+72h`) due to nonlinear track bifurcation; `+72h` is excluded from operational deployment.
* **Impact Estimates:** Coastal population and cropland exposure estimates (`impact/earth_impact_engine.py`) represent first-order risk screening proxies and require local hydrological coupling for evacuation orders.
