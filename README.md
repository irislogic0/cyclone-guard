# 🌀 CYCLONE GUARD AI v2.0
**Physics-Informed AI Early Warning System for Tropical Cyclone Track Bifurcation & Multi-Horizon Forecasting**

## 📌 Overview
**CYCLONE GUARD AI** combines fluid dynamics (the Vortex Repulsion Criterion **$K_{rep}$**) with multi-output machine learning trained on 20 years of NHC/NOAA satellite records (2004–2023) to predict cyclone trajectories, intensity, pressure drops, rainfall, and dangerous binary cyclone interactions across **+6h, +12h, +24h, +48h, and +72h** horizons.

## 🔬 Scientific Foundation ($K_{rep}$)
When two tropical cyclones approach within 1,400 km, their interaction is governed by the circulation balance between their cyclonic cores and outer anticyclonic shields:

$$K_{rep} = \left(\frac{V_{shield,1} R_{shield,1}}{V_{core,1} R_{core,1}} + \frac{V_{shield,2} R_{shield,2}}{V_{core,2} R_{core,2}}\right) \cdot \exp\left(1 - \frac{d}{R_{shield,1} + R_{shield,2}}\right) \cdot \frac{\min(V_{core,1}, V_{core,2})}{\max(V_{core,1}, V_{core,2})}$$

* **$K_{rep} < 1$**: Core attraction dominates (Fujiwhara merger / absorption).
* **$K_{rep} \approx 1$**: Orbital locking (analogous to polar vortex polygons on Jupiter).
* **$K_{rep} > 1$**: Anticyclonic shield repulsion (sudden track bifurcation / deflection).

## 📊 Validation Results (NHC/NOAA 2004–2023)
* **5-Fold Cross-Validation Benchmark:** Incorporating $K_{rep}$ and its time derivative ($dK_{rep}/dt$) reduced 24-hour trajectory distance error by **15.9%** compared to baseline models without physical shield features.

## 🚀 Repository Contents
* `app.py` — Interactive Streamlit web dashboard for real-time forecasting and impact assessment (population, agriculture, livestock).
* `cyclone_guard_engine_v2.pkl` — Pre-trained Multi-Horizon Random Forest forecasting engine (+6h to +72h).
* `cyclone_guard_ai_mapa_zagrozen.html` — Standalone interactive threat map.
* `requirements.txt` — Python dependencies for cloud deployment.
