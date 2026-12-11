# 📡 CYCLONE GUARD v3.4 — Multi-Model NWP Residual Post-Processing & Split Conformal Uncertainty (+24h)

<img width="3900" height="1560" alt="cyclone_guard_results_2026" src="https://github.com/user-attachments/assets/31445e3c-0f14-47e7-aba0-a4b868c534ca" />

**CYCLONE GUARD v3.4** is an open-source operational post-processing and uncertainty quantification workstation for **+24h tropical cyclone track guidance** across the North Atlantic (`AL`) and Eastern North Pacific (`EP`) basins.

Instead of predicting storm tracks from raw kinematics alone, the framework learns a **residual correction** on top of real-time operational multi-model NWP consensus (`GFS`, `HWRF`, `UKMO`, `CMC` via NOAA ATCF) and calibrates dynamic **90% Split Conformal Prediction cones** scaled by inter-model spread, paired with a **Selective Abstention Gate** for high-risk regimes.

---

## 🔬 Key Scientific & Empirical Results

All metrics below were obtained under strict **temporal out-of-sample protocols** (zero data leakage) using official NOAA/NHC Best Track (`b-deck`) and operational guidance (`a-deck`) archives.

### 1. Multi-Year Clustered Validation in High-Uncertainty Regimes (`2020–2026`)
To account for temporal autocorrelation within individual storms, evaluation was performed via **Leave-One-Year-Out cross-validation** across **102 independent tropical cyclones** (`N = 511` synoptic steps where inter-model NWP spread exceeds `90 km`):

| Method (+24h Horizon, `N = 511` High-Spread Steps across 102 Storms) | Mean Track Error (MAE) | Statistical Significance (Storm-Clustered) |
| :--- | :---: | :--- |
| **Raw Multi-Model NWP Consensus (`GFS + HWRF + UKMO + CMC`)** | `95.35 km` | Baseline |
| **CYCLONE GUARD v3.4 (`Residual Post-Processor`)** | **`90.60 km`** | **`Δ = -4.76 km (-5.0%)`** |
| **Storm-Level Block Bootstrap 95% CI & Hypothesis Tests** | `[-7.21 km, -2.42 km]` | **Paired t-test `p = 0.0101` \| Wilcoxon `p = 0.0030`** |

### 2. Blind Out-of-Time Test on the 2026 Hurricane Season (`N = 149` Steps)
Using residual weights trained strictly on historical data and conformal quantiles ($\hat{q}_{0.90}$) calibrated exclusively on the **2023** season, the model was evaluated blind on **18 storms from the 2026 season**:
* **Track Error Reduction:** Reduced standalone kinematic baseline MAE from `170.8 km` down to **`63.1 km`** (median: **`54.6 km`**; paired NHC `OFCL` benchmark on `N = 92` common steps: `49.7 km` vs. `63.0 km`).
* **Conformal Cone Sharpness:** Achieved a median 90% uncertainty radius of **`103.3 km`** (IQR: `81.6–131.2 km`) — sharper than the standard `~115–130 km` operational NHC +24h cone.
* **Empirical Coverage Stability:** Maintained **`87.2%` empirical coverage** (`130 / 149` fixes enclosed within the 90% cone) three years past the 2023 calibration window, computed strictly as:
  $$\text{Coverage} = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}\left(E_i \le R_i\right), \quad R_i = \max\left(30.0,\; 25.0 + 0.85 \cdot \text{Spread}_i\right) \cdot \hat{q}_{0.90}$$

---

## ⚠️ Scope & Known Limitations
* **Track Only (No Intensity / RI Head):** The current model outputs +24h geographic coordinates (`Lat`, `Lon`) and spatial uncertainty cones; it does not forecast maximum sustained winds (`Vmax`) or rapid intensification (`RI`).
* **Basin Domain:** Trained and calibrated strictly on North Atlantic (`AL`) and Eastern Pacific (`EP`) storms.
* **NWP Dependency:** Operational v3.4 inference requires active multi-model NWP guidance inputs (`GFS`, `HWRF`, `UKMO`, `CMC`).

---

## 🚀 Quickstart & Repository Structure

### Run Locally
```bash
git clone # 📡 CYCLONE GUARD v3.4 — Multi-Model NWP Residual Post-Processing & Split Conformal Uncertainty (+24h)

[![Live Workstation](https://shields.io)](https://streamlit.app)
[![Python 3.10+](https://shields.io)](https://python.org)
[![License: MIT](https://shields.io)](LICENSE)

![CYCLONE GUARD v3.4 Benchmark](cyclone_guard_results_2026.png)

**CYCLONE GUARD v3.4** is an open-source operational post-processing and uncertainty quantification workstation for **+24h tropical cyclone track guidance** across the North Atlantic (`AL`) and Eastern North Pacific (`EP`) basins.

Instead of predicting storm tracks from raw kinematics alone, the framework learns a **residual correction** on top of real-time operational multi-model NWP consensus (`GFS`, `HWRF`, `UKMO`, `CMC` via NOAA ATCF) and calibrates dynamic **90% Split Conformal Prediction cones** scaled by inter-model spread, paired with a **Selective Abstention Gate** for high-risk regimes.

---

## 🔬 Key Scientific & Empirical Results

All metrics below were obtained under strict **temporal out-of-sample protocols** (zero data leakage) using official NOAA/NHC Best Track (`b-deck`) and operational guidance (`a-deck`) archives.

### 1. Multi-Year Clustered Validation in High-Uncertainty Regimes (`2020–2026`)
To account for temporal autocorrelation within individual storms, evaluation was performed via **Leave-One-Year-Out cross-validation** across **102 independent tropical cyclones** (`N = 511` synoptic steps where inter-model NWP spread exceeds `90 km`):

| Method (+24h Horizon, `N = 511` High-Spread Steps across 102 Storms) | Mean Track Error (MAE) | Statistical Significance (Storm-Clustered) |
| :--- | :---: | :--- |
| **Raw Multi-Model NWP Consensus (`GFS + HWRF + UKMO + CMC`)** | `95.35 km` | Baseline |
| **CYCLONE GUARD v3.4 (`Residual Post-Processor`)** | **`90.60 km`** | **`Δ = -4.76 km (-5.0%)`** |
| **Storm-Level Block Bootstrap 95% CI & Hypothesis Tests** | `[-7.21 km, -2.42 km]` | **Paired t-test `p = 0.0101` \| Wilcoxon `p = 0.0030`** |

### 2. Blind Out-of-Time Test on the 2026 Hurricane Season (`N = 149` Steps)
Using residual weights trained strictly on historical data and conformal quantiles ($\hat{q}_{0.90}$) calibrated exclusively on the **2023** season, the model was evaluated blind on **18 storms from the 2026 season**:
* **Track Error Reduction:** Reduced standalone kinematic baseline MAE from `170.8 km` down to **`63.1 km`** (median: **`54.6 km`**; paired NHC `OFCL` benchmark on `N = 92` common steps: `49.7 km` vs. `63.0 km`).
* **Conformal Cone Sharpness:** Achieved a median 90% uncertainty radius of **`103.3 km`** (IQR: `81.6–131.2 km`) — sharper than the standard `~115–130 km` operational NHC +24h cone.
* **Empirical Coverage Stability:** Maintained **`87.2%` empirical coverage** (`130 / 149` fixes enclosed within the 90% cone) three years past the 2023 calibration window, computed strictly as:
  $$\text{Coverage} = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}\left(E_i \le R_i\right), \quad R_i = \max\left(30.0,\; 25.0 + 0.85 \cdot \text{Spread}_i\right) \cdot \hat{q}_{0.90}$$

---

## ⚠️ Scope & Known Limitations
* **Track Only (No Intensity / RI Head):** The current model outputs +24h geographic coordinates (`Lat`, `Lon`) and spatial uncertainty cones; it does not forecast maximum sustained winds (`Vmax`) or rapid intensification (`RI`).
* **Basin Domain:** Trained and calibrated strictly on North Atlantic (`AL`) and Eastern Pacific (`EP`) storms.
* **NWP Dependency:** Operational v3.4 inference requires active multi-model NWP guidance inputs (`GFS`, `HWRF`, `UKMO`, `CMC`).

---

## 🚀 Quickstart & Repository Structure

### Run Locally
```bash
git clone # 📡 CYCLONE GUARD v3.4 — Multi-Model NWP Residual Post-Processing & Split Conformal Uncertainty (+24h)

[![Live Workstation](https://shields.io)](https://streamlit.app)
[![Python 3.10+](https://shields.io)](https://python.org)
[![License: MIT](https://shields.io)](LICENSE)

![CYCLONE GUARD v3.4 Benchmark](cyclone_guard_results_2026.png)

**CYCLONE GUARD v3.4** is an open-source operational post-processing and uncertainty quantification workstation for **+24h tropical cyclone track guidance** across the North Atlantic (`AL`) and Eastern North Pacific (`EP`) basins.

Instead of predicting storm tracks from raw kinematics alone, the framework learns a **residual correction** on top of real-time operational multi-model NWP consensus (`GFS`, `HWRF`, `UKMO`, `CMC` via NOAA ATCF) and calibrates dynamic **90% Split Conformal Prediction cones** scaled by inter-model spread, paired with a **Selective Abstention Gate** for high-risk regimes.

---

## 🔬 Key Scientific & Empirical Results

All metrics below were obtained under strict **temporal out-of-sample protocols** (zero data leakage) using official NOAA/NHC Best Track (`b-deck`) and operational guidance (`a-deck`) archives.

### 1. Multi-Year Clustered Validation in High-Uncertainty Regimes (`2020–2026`)
To account for temporal autocorrelation within individual storms, evaluation was performed via **Leave-One-Year-Out cross-validation** across **102 independent tropical cyclones** (`N = 511` synoptic steps where inter-model NWP spread exceeds `90 km`):

| Method (+24h Horizon, `N = 511` High-Spread Steps across 102 Storms) | Mean Track Error (MAE) | Statistical Significance (Storm-Clustered) |
| :--- | :---: | :--- |
| **Raw Multi-Model NWP Consensus (`GFS + HWRF + UKMO + CMC`)** | `95.35 km` | Baseline |
| **CYCLONE GUARD v3.4 (`Residual Post-Processor`)** | **`90.60 km`** | **`Δ = -4.76 km (-5.0%)`** |
| **Storm-Level Block Bootstrap 95% CI & Hypothesis Tests** | `[-7.21 km, -2.42 km]` | **Paired t-test `p = 0.0101` \| Wilcoxon `p = 0.0030`** |

### 2. Blind Out-of-Time Test on the 2026 Hurricane Season (`N = 149` Steps)
Using residual weights trained strictly on historical data and conformal quantiles ($\hat{q}_{0.90}$) calibrated exclusively on the **2023** season, the model was evaluated blind on **18 storms from the 2026 season**:
* **Track Error Reduction:** Reduced standalone kinematic baseline MAE from `170.8 km` down to **`63.1 km`** (median: **`54.6 km`**; paired NHC `OFCL` benchmark on `N = 92` common steps: `49.7 km` vs. `63.0 km`).
* **Conformal Cone Sharpness:** Achieved a median 90% uncertainty radius of **`103.3 km`** (IQR: `81.6–131.2 km`) — sharper than the standard `~115–130 km` operational NHC +24h cone.
* **Empirical Coverage Stability:** Maintained **`87.2%` empirical coverage** (`130 / 149` fixes enclosed within the 90% cone) three years past the 2023 calibration window, computed strictly as:
  $$\text{Coverage} = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}\left(E_i \le R_i\right), \quad R_i = \max\left(30.0,\; 25.0 + 0.85 \cdot \text{Spread}_i\right) \cdot \hat{q}_{0.90}$$

---

## ⚠️ Scope & Known Limitations
* **Track Only (No Intensity / RI Head):** The current model outputs +24h geographic coordinates (`Lat`, `Lon`) and spatial uncertainty cones; it does not forecast maximum sustained winds (`Vmax`) or rapid intensification (`RI`).
* **Basin Domain:** Trained and calibrated strictly on North Atlantic (`AL`) and Eastern Pacific (`EP`) storms.
* **NWP Dependency:** Operational v3.4 inference requires active multi-model NWP guidance inputs (`GFS`, `HWRF`, `UKMO`, `CMC`).

---

## 🚀 Quickstart & Repository Structure

### Run Locally
```bash
git clone https://github.com
cd cyclone-guard
pip install -r requirements.txt
streamlit run app.py
```

### Repository Files
* `app.py` — Interactive Streamlit workstation with live +24h track correction, dynamic conformal cone mapping, and Selective Abstention Gate.
* `cyclone_guard_v3_4.pkl` — Serialized Ridge residual correctors and 2023-calibrated conformal quantile ($\hat{q}_{0.90}$).
* `season_2026_verified_benchmark.csv` — Verified out-of-time 2026 season dataset (`N = 149` steps across 18 storms).
* `cyclone_guard_results_2026.png` — Publication-ready summary figure of clustered error reduction and conformal calibration.
* `VALIDATION_REPORT.md` — Detailed methodology, ablation history, and statistical audit notes.
* `train.py` — Reproducible feature engineering and physical coupling utilities.

---

## 🤝 Collaboration & Contact
Open to research collaborations, open-source contributions, or **AI Weather / Uncertainty Quantification** roles — feel free to open a GitHub issue or reach out directly!

cd cyclone-guard
pip install -r requirements.txt
streamlit run app.py
```

### Repository Files
* `app.py` — Interactive Streamlit workstation with live +24h track correction, dynamic conformal cone mapping, and Selective Abstention Gate.
* `cyclone_guard_v3_4.pkl` — Serialized Ridge residual correctors and 2023-calibrated conformal quantile ($\hat{q}_{0.90}$).
* `season_2026_verified_benchmark.csv` — Verified out-of-time 2026 season dataset (`N = 149` steps across 18 storms).
* `cyclone_guard_results_2026.png` — Publication-ready summary figure of clustered error reduction and conformal calibration.
* `VALIDATION_REPORT.md` — Detailed methodology, ablation history, and statistical audit notes.
* `train.py` — Reproducible feature engineering and physical coupling utilities.

---

## 🤝 Collaboration & Contact
Open to research collaborations, open-source contributions, or **AI Weather / Uncertainty Quantification** roles — feel free to open a GitHub issue or reach out directly!

cd cyclone-guard
pip install -r requirements.txt
streamlit run app.py
```

### Repository Files
* `app.py` — Interactive Streamlit workstation with live +24h track correction, dynamic conformal cone mapping, and Selective Abstention Gate.
* `cyclone_guard_v3_4.pkl` — Serialized Ridge residual correctors and 2023-calibrated conformal quantile ($\hat{q}_{0.90}$).
* `season_2026_verified_benchmark.csv` — Verified out-of-time 2026 season dataset (`N = 149` steps across 18 storms).
* `cyclone_guard_results_2026.png` — Publication-ready summary figure of clustered error reduction and conformal calibration.
* `VALIDATION_REPORT.md` — Detailed methodology, ablation history, and statistical audit notes.
* `train.py` — Reproducible feature engineering and physical coupling utilities.

---

## 🤝 Collaboration & Contact
Open to research collaborations, open-source contributions, or **AI Weather / Uncertainty Quantification** roles — feel free to open a GitHub issue or reach out directly!
