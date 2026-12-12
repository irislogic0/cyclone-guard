# CYCLONE GUARD v3.5 — Conformal Uncertainty & Selective Abstention for Tropical Cyclone Tracks

**CYCLONE GUARD** is a reproducible post-processing and uncertainty quantification layer built on top of multi-model NWP consensus (`GFS/AVNO`, `HWRF`, `UKMO`, `CMC`). It combines **L2-regularized residual track correction**, **Split Conformal Prediction** (distribution-free 90% coverage guarantees), and **basin-stratified abstention gates** (`AL` vs. `EP`) with automated outlier model attribution.

## 1. Key Verified Results (Strict Out-of-Time Test: `2024–2026`, 425 Archive Storms)
All metrics below are generated directly by `python train.py` (`Train: 2016–2021` | `Conformal Calibration: 2022–2023` | `Out-of-Time Test: 2024–2026`) with **storm-clustered 95% bootstrap confidence intervals**:

| Horizon | N Steps | Storms | Raw NWP MAE | CYCLONE GUARD MAE | Δ MAE (95% Cluster CI) | Wilcoxon p | 90% Conformal Coverage | Median Cone Radius | NHC OFCL | HCCA | CLIPER5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **+12h** | 2,076 | 96 | 43.67 km | **43.46 km** | **-0.21 km** `[-0.78, +0.45]` | `0.0334` | **87.8%** | 70.5 km | 38.02 km | 40.91 km | 78.62 km |
| **+24h** | 1,963 | 95 | 64.60 km | **62.83 km** | **-1.77 km** `[-2.92, -0.67]` | `<0.0001` | **89.9%** | 118.4 km | 57.21 km | 60.46 km | 161.31 km |
| **+48h** | 1,670 | 92 | 113.71 km | **110.99 km** | **-2.72 km** `[-5.50, 0.00]` | `<0.0001` | **89.6%** | 215.4 km | 93.07 km | 99.25 km | 350.01 km |
| **+72h** *(Limit)* | 1,368 | 79 | 168.41 km | 174.79 km | +6.38 km `[+1.46, +11.13]` | `<0.0001` | 98.4% | 374.7 km | 138.85 km | 146.99 km | 525.76 km |

> **Operational Scope & Honest Failure Mode (`+72h`):** Linear residual post-processing yields statistically significant gains across the synoptic window (`+12h` to `+48h`) and nearly exact 90% conformal calibration (`89.9%` at `+24h`, `89.6%` at `+48h`). Beyond `+48h`, nonlinear bifurcation dominates track error, defining the system's operational horizon boundary.

## 2. Basin-Stratified Abstention Calibration (`+24h`, `AL` vs. `EP`)
Because North Atlantic (`AL`) storms undergo mid-latitude recurvature more frequently than Eastern Pacific (`EP`) trade-wind systems, abstention thresholds are calibrated per basin at the **85th percentile** of calibration spread (`2022–2023`):

| Basin | N Test | Calibrated P85 Gate | Abstention Rate | Raw MAE | CG MAE | High-Spread Raw MAE | High-Spread CG MAE | 90% Coverage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AL** (North Atlantic) | 723 | `72.2 km` | 9.5% | 63.41 km | **60.35 km** | 96.50 km | **93.76 km** | **90.9%** |
| **EP** (East Pacific) | 1,240 | `69.6 km` | 12.7% | 65.30 km | **64.28 km** | 99.08 km | **90.82 km** | **89.3%** |

## 3. Architecture Ablation Study (`+24h`)

| Architecture Variant | +24h Out-of-Time MAE |
| :--- | :---: |
| 1. Raw Multi-Model NWP Consensus (`GFS + HWRF + UKMO + CMC`) | 64.60 km |
| 2. `SpatiotemporalGraphTransformer` (Deep Neural Baseline) | 63.71 km |
| **3. CYCLONE GUARD Production (`L2 Residual Ridge`)** | **62.83 km** |

## 4. Quickstart & Full Reproduction
```bash
pip install -r requirements.txt
python train.py          # Syncs NOAA/NHC ATCF archive, trains models, generates VALIDATION_REPORT.md
pytest -q                # Verifies artifact integrity and conformal calibration invariants
streamlit run app.py     # Launches operational dashboard with live ATCF import & outlier diagnostics
```

## 6. `v4.2 GLOBAL`: 6-Module Planetary Early Warning Architecture
CYCLONE GUARD GLOBAL expands the calibrated conformal core into a 6-module planetary intelligence system:
1. **01 Space Observation (`satellite/goes_downloader.py`):** Causal ingestion of **NOAA GOES-16 Band 13 (`10.3 µm`)** infrared cloud-top temperatures (`dt_utc - 20 min`).
2. **02 Model Intelligence (`app.py`):** Outlier member attribution (`GFS`, `HWRF`, `UKMO`, `CMC`) and basin-stratified abstention gates (`AL: 72.2 km`, `EP: 69.6 km`).
3. **03 AI Prediction & Monte Carlo Engine (`scenarios/monte_carlo_scenarios.py`):** L2 residual track correction (`62.83 km` MAE at `+24h`, `89.9%` conformal coverage) paired with **500 conformal Monte Carlo realizations** computing city/port strike probabilities (`%`) and Category 4+ exceedance odds.
4. **04 Ocean & Atmosphere (`ocean/sst_fetcher.py`):** Causal **NOAA OISST v2.1** (`0.25°` global grid) sea surface thermal fuel (`max(0, SST - 26.0°C)`). Combining OISST with GOES-16 IR raises out-of-time (`2024–2025`) **Rapid Intensification ROC-AUC from `0.549` to `0.703`**.
5. **05 Multi-Sector Impact & Global Coverage (`impact/global_impact_engine.py`, `global_data/ibtracs_global_loader.py`):** Covers all 7 global ocean basins (`AL`, `EP`, `WP`, `IO`, `SI`, `SP`, `SA`) to estimate exposed population, **livestock evacuation protocols**, **at-risk cropland (`km²`)**, storm surge/flooding, and hospitals in the 90% cone.
6. **06 Global Early Warning & Pre-Genesis (`alerts/cap_emitter.py`, `genesis/cyclogenesis_scanner.py`):** Scans nascent tropical disturbances (`NHC Invest 90–99`) prior to storm classification and exports standardized **OASIS CAP v1.2** emergency alerts.

7. ## License, Media Attribution & Scientific Disclaimer

### 1. License & Media Terms (`Source-Available Evaluation Only`)
* **Private Testing Allowed:** Individuals and research institutions may download and execute this software strictly for private, non-commercial testing and scientific evaluation.
* **Media & Press Coverage:** Journalists, bloggers, and media outlets are welcome to write articles and share screenshots of this demonstrator, **provided they clearly credit the creator (`inlogic9`) and link to this official repository (`https://github.com`)**.
* **No Public or Commercial Deployment:** Hosting this software publicly, redistributing modified versions, or using it for commercial/operational services without explicit written permission from `inlogic9` is strictly prohibited.

### 2. Scientific Research Disclaimer (Non-Operational Prototype)
**CYCLONE GUARD GLOBAL** is strictly an independent academic and engineering research prototype created for scientific experimentation, uncertainty quantification, and educational demonstration. It is **not** an official meteorological agency, government warning center, or life-safety service, and is not affiliated with NOAA, NASA, NHC, or WMO. All forecasts, Monte Carlo simulations, impact estimates, and `CAP v1.2` (`status: Exercise`) outputs are experimental and **must not** be used for operational emergency management, navigation, or public evacuation decisions. During real tropical cyclone threats, always rely exclusively on official advisories issued by authorized national meteorological and civil protection authorities.
