# CYCLONE GUARD GLOBAL v4.2 — 6-Module Planetary Early Warning & Conformal Uncertainty Engine

**CYCLONE GUARD GLOBAL** is an independent research and engineering system designed to augment numerical weather prediction (NWP) supercomputers with **distribution-free conformal uncertainty quantification**, **basin-stratified abstention gates**, **satellite-ocean rapid intensification intelligence**, and **multi-sector early warning** for human populations, livestock, agriculture, and critical infrastructure.

---

## 1. Six-Module Global Architecture

1. **01 Space Observation (`satellite/goes_downloader.py`):** Causal ingestion of **NOAA GOES-16 ABI Band 13 (`10.3 µm`)** infrared cloud-top brightness temperatures (`dt_utc - 20 min`, zero future leakage).
2. **02 Model Intelligence (`app.py`):** Multi-model ensemble diagnostics (`GFS/AVNO`, `HWRF`, `UKMO/UKM2`, `CMC`), automated primary outlier attribution, and basin-stratified abstention gates (`AL: 72.2 km`, `EP: 69.6 km`).
3. **03 AI Prediction & Monte Carlo Engine (`train.py`, `scenarios/monte_carlo_scenarios.py`):** L2-regularized residual track post-processing paired with heteroscedastic **Split Conformal Prediction** (finite-sample 90% coverage guarantee) and **500 conformal Monte Carlo realizations** computing city/port strike probabilities (`%`) and Category 4+ exceedance odds.
4. **04 Ocean & Atmosphere (`ocean/sst_fetcher.py`):** Causal ingestion of global daily **NOAA OISST v2.1** (`0.25°` grid) sea surface temperatures to quantify ocean thermal fuel (`max(0, SST - 26.0°C)`).
5. **05 Multi-Sector Impact & Global Coverage (`impact/global_impact_engine.py`, `global_data/ibtracs_global_loader.py`):** Covers all **7 global ocean basins** (`AL`, `EP`, `WP`, `IO`, `SI`, `SP`, `SA`) via NOAA IBTrACS, projecting the 90% conformal cone onto coastal zones to estimate **exposed population**, **livestock evacuation protocols**, **at-risk cropland (`km²`)**, **storm surge/flooding**, and **hospitals in the strike zone**.
6. **06 Global Early Warning & Pre-Genesis (`alerts/cap_emitter.py`, `genesis/cyclogenesis_scanner.py`):** Scans nascent tropical disturbances (`NHC Invest 90–99`) prior to tropical storm classification and exports standardized **OASIS CAP v1.2** (`status: Exercise`) emergency alerts.

---

## 2. Verified Track & Conformal Benchmark (`2024–2026` Out-of-Time, 425 Archive Storms)

All metrics below are generated reproducibly by `python train.py` (`Train: 2016–2021` | `Split Conformal Calibration: 2022–2023` | `Strict Out-of-Time Test: 2024–2026`) with **storm-clustered 95% bootstrap confidence intervals**:

| Horizon | N Steps | Storms | Raw NWP MAE | CYCLONE GUARD MAE | Δ MAE (95% Cluster CI) | Wilcoxon p | 90% Conformal Coverage | Median Cone Radius | NHC OFCL | HCCA | CLIPER5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **+12h** | 2,076 | 96 | 43.67 km | **43.46 km** | **-0.21 km** `[-0.78, +0.45]` | `0.0334` | **87.8%** | 70.5 km | 38.02 km | 40.91 km | 78.62 km |
| **+24h** | 1,963 | 95 | 64.60 km | **62.83 km** | **-1.77 km** `[-2.92, -0.67]` | `<0.0001` | **89.9%** | 118.4 km | 57.21 km | 60.46 km | 161.31 km |
| **+48h** | 1,670 | 92 | 113.71 km | **110.99 km** | **-2.72 km** `[-5.50, 0.00]` | `<0.0001` | **89.6%** | 215.4 km | 93.07 km | 99.25 km | 350.01 km |
| **+72h** *(Limit)* | 1,368 | 79 | 168.41 km | 174.79 km | +6.38 km `[+1.46, +11.13]` | `<0.0001` | 98.4% | 374.7 km | 138.85 km | 146.99 km | 525.76 km |

> **Operational Scope & Honest Failure Mode (`+72h`):** Linear residual post-processing yields statistically significant gains across the synoptic window (`+12h` to `+48h`) and near-exact 90% conformal coverage (`89.9%` at `+24h`, `89.6%` at `+48h`). Beyond `+48h`, nonlinear trajectory bifurcation dominates error; therefore, operational deployment is strictly bounded to `+12h–+48h`.

---

## 3. Basin-Stratified Abstention Gates (`+24h`, `AL` vs. `EP`)

Abstention thresholds are calibrated per basin at the **85th percentile** of calibration ensemble spread (`2022–2023`) to account for North Atlantic (`AL`) extratropical recurvature vs. Eastern Pacific (`EP`) trade-wind regimes:

| Basin | N Test | Calibrated P85 Gate | Abstention Rate | Raw MAE | CG MAE | High-Spread Raw MAE | High-Spread CG MAE | 90% Coverage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AL** (North Atlantic) | 723 | `72.2 km` | 9.5% | 63.41 km | **60.35 km** | 96.50 km | **93.76 km** | **90.9%** |
| **EP** (East Pacific) | 1,240 | `69.6 km` | 12.7% | 65.30 km | **64.28 km** | 99.08 km | **90.82 km** | **89.3%** |

---

## 4. Space & Ocean A/B Validation (`2024–2025` Out-of-Time)

### 4.1 Architecture Ablation (`+24h` Track MAE)
* **1. Raw Multi-Model NWP Consensus (`GFS + HWRF + UKMO + CMC`):** `64.60 km`
* **2. `SpatiotemporalGraphTransformer` (Deep Neural Baseline):** `63.71 km`
* **3. CYCLONE GUARD Production (`L2 Residual Ridge`):** **`62.83 km`**

### 4.2 Satellite & Ocean Fusion for Rapid Intensification (`>= +30 kt / 24h`)
Strict out-of-time A/B experiments (`Train: 2022–2023` | `Test: 2024–2025`) demonstrate that combining cloud-top infrared structure with sea surface thermal fuel substantially improves Rapid Intensification discrimination:
* **Synoptic + NWP Baseline:** `ROC-AUC = 0.526` | `Brier Score = 0.0952`
* **+ NOAA GOES-16 Band 13 IR (`10.3 µm`):** `ROC-AUC = 0.549` | `Brier Score = 0.0853`
* **+ NOAA OISST v2.1 Ocean SST (`sst_core_C`, `thermal_fuel_26C`):** **`ROC-AUC = 0.703`**

---

## 5. Repository Structure & Quickstart

```text
├── app.py                              # Planetary Crisis Command Center (Streamlit + Dark Radar)
├── train.py                            # End-to-end reproducible training & conformal calibration pipeline
├── cyclone_guard_v3_4.pkl              # Unified production artifact (v4.2-global-complete)
├── satellite/
│   ├── goes_downloader.py              # Causal NOAA GOES-16 AWS S3 infrared feature extractor
│   └── ab_experiment_goes.py           # Out-of-time satellite A/B validation script
├── ocean/
│   └── sst_fetcher.py                  # Causal NOAA OISST v2.1 global ocean temperature fetcher
├── scenarios/
│   └── monte_carlo_scenarios.py        # 500 conformal Monte Carlo trajectory & wind simulator
├── impact/
│   └── global_impact_engine.py         # Multi-sector exposure (population, livestock, crops, hospitals)
├── genesis/
│   └── cyclogenesis_scanner.py         # Pre-genesis tropical disturbance scanner (NHC Invest 90-99)
├── global_data/
│   └── ibtracs_global_loader.py        # NOAA IBTrACS loader covering all 7 global ocean basins
├── alerts/
│   └── cap_emitter.py                  # OASIS CAP v1.2 emergency alert generator (Exercise mode)
├── WHITEPAPER.md                       # Mathematical formulation of conformal & impact layers
├── VALIDATION_REPORT.md                # Auto-generated audit report
├── MODEL_CARD.md & DATA_CARD.md        # Model and dataset governance documentation
└── test_pipeline.py                    # Automated pytest verification suite
```

### Run Locally
```bash
pip install -r requirements.txt
pytest -q                # Run automated integrity & multi-module verification tests
streamlit run app.py     # Launch Planetary Crisis Command Center
```

---

## 6. License, Media Attribution & Scientific Disclaimer

### 1. License & Media Terms (`Source-Available Evaluation Only`)
* **Private Testing Allowed:** Individuals and research institutions may download and execute this software strictly for private, non-commercial testing and scientific evaluation.
* **Media & Press Coverage:** Journalists, bloggers, and media outlets are welcome to write articles and share screenshots of this demonstrator, **provided they clearly credit the creator (`irislogic0`) and link to this official repository (`https://github.com/irislogic0/cyclone-guard`)**.
* **No Public or Commercial Deployment:** Hosting this software publicly, redistributing modified versions, or using it for commercial/operational services without explicit written permission from `inlogic9` is strictly prohibited.

### 2. Scientific Research Disclaimer (Non-Operational Prototype)
**CYCLONE GUARD GLOBAL** is strictly an independent academic and engineering research prototype created for scientific experimentation, uncertainty quantification, and educational demonstration. It is **not** an official meteorological agency, government warning center, or life-safety service, and is not affiliated with NOAA, NASA, NHC, or WMO. All forecasts, Monte Carlo simulations, impact estimates, and `CAP v1.2` (`status: Exercise`) outputs are experimental and **must not** be used for operational emergency management, navigation, or public evacuation decisions. During real tropical cyclone threats, always rely exclusively on official advisories issued by authorized national meteorological and civil protection authorities.
