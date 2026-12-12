# Technical Whitepaper: Distribution-Free Uncertainty Quantification and Basin-Stratified Selective Prediction for Tropical Cyclone Track Consensus

## 1. Problem Formulation
Operational tropical cyclone track forecasting relies heavily on dynamical multi-model consensus (`GFS/AVNO`, `HWRF`, `UKMO`, `CMC`). While unweighted consensus reduces individual model variance, it suffers from two operational limitations:
1. **Regime-dependent systematic bias** linked to storm translation velocity, latitude, and basin steering regimes.
2. **Lack of finite-sample coverage guarantees** when dynamical guidance bifurcates during recurvature or extratropical transition.

## 2. Mathematical Framework
### 2.1 L2-Regularized Residual Track Correction
Given synoptic state vector $\mathbf{x}_t = [S_t, N_t, \phi_t, \lambda_t, V_t, \Delta\phi_{6h}, \Delta\lambda_{6h}]^\top$ (where $S_t$ is multi-model spread in km and $N_t$ is active ensemble count), CYCLONE GUARD predicts residual coordinate offsets $(\widehat{\Delta\phi}_\tau, \widehat{\Delta\lambda}_\tau)$ relative to the dynamical consensus $(\bar{\phi}_{t+\tau}, \bar{\lambda}_{t+\tau})$ via L2-regularized regression ($\alpha = 10.0$). Ablation experiments (`2024–2026` out-of-time) confirm that L2 residual regression (`62.83 km` MAE at `+24h`) outperforms both raw consensus (`64.60 km`) and a `SpatiotemporalGraphTransformer` (`63.71 km`) without overfitting synoptic noise.

### 2.2 Spread-Normalized Split Conformal Prediction
To construct valid prediction cones without Gaussian error assumptions, we define a heteroscedastic scale function:
$$\sigma(S_t) = \max\left(30.0,\; 25.0 + 0.85 \cdot S_t\right)$$
On a strictly disjoint calibration set $\mathcal{D}_{\text{cal}}$ (`2022–2023`), we compute nonconformity scores $s_i = d_{\text{Haversine}}(\hat{\mathbf{y}}_i, \mathbf{y}_i) / \sigma(S_i)$ and extract the finite-sample corrected $(1-\alpha)$ quantile:
$$q_{1-\alpha} = \text{Quantile}\left(\{s_i\}_{i \in \mathcal{D}_{\text{cal}}},\; \frac{\lceil (|\mathcal{D}_{\text{cal}}| + 1)(1 - \alpha) \rceil}{|\mathcal{D}_{\text{cal}}|}\right)$$
For `+24h` ($\alpha = 0.10$), $q_{0.90} = 2.2244$, yielding **89.9% empirical coverage** on `2024–2026` (`N = 1,963`).

### 2.3 Basin-Stratified Abstention Gate & Outlier Attribution
Because North Atlantic (`AL`) systems exhibit higher spread variance due to mid-latitude recurvature than Eastern Pacific (`EP`) trade-wind tracks, CYCLONE GUARD calibrates basin-specific 85th-percentile spread thresholds (`AL: 72.2 km`, `EP: 69.6 km`) alongside the runtime conformal radius gate (`cone_90 > 190.2 km`). When triggered, the diagnostic engine isolates the dynamical member with maximum great-circle deviation from the consensus centroid.

## 3. Limitations & Operational Boundaries
* **Horizon Ceiling (`+72h`):** Beyond `+48h`, trajectory errors grow nonlinearly (`+6.38 km` degradation at `+72h`). Operational deployment is restricted to `+12h`, `+24h`, and `+48h`.
* **Data Dependency:** Requires at least two active dynamical models among `{AVNO, HWRF, UKM2, CMC}` at synoptic cycles (`00, 06, 12, 18 UTC`).
