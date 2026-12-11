# CYCLONE GUARD v2.1 — Meteorological & Agro-Defense Workstation
**Physics-Gated Early Warning System for Tropical Cyclone Track Bifurcation, Multi-Horizon Forecasting (+6h to +72h), Agricultural Protection & Emergency Decision Support**

## Key Capabilities & Validation
* **Physics-Gated Mixture of Experts ($K_{rep}$):** Combines a sequential neural network (MLP) and Random Forest gated by the **Vortex Repulsion Criterion ($K_{rep}$)**. In strict out-of-sample cross-basin validation (trained on Atlantic 2004–2019, tested on Pacific 2020–2023), achieved **21.1 km MAE at +6h** (outperforming NHC 35 km and ECMWF 32 km references).
* **Agricultural & Livestock Protection Module:** Flood inundation forecasting, crop loss matrices, livestock evacuation timelines, and farm hardening directives.
* **Emergency Decision Support System (EOC / API):** Spatial risk swath maps (100 km / 250 km), cubic wind-damage financial loss modeling (USD), 160-char SMS dispatches, and REST API JSON webhook payloads.
* **Multi-Source Telemetry Fusion:** NHC/NOAA best-track archives + ECMWF ERA5 boundary-layer reanalysis.

## Repository Contents
* `app.py` — Complete Synoptic & Agro-Defense Workstation (Streamlit).
* `VALIDATION_REPORT.md` — Full independent cross-basin & multi-season validation report.
* `cyclone_guard_threat_map.html` — Standalone interactive threat and exposure map.
* `requirements.txt` — Python dependencies.
* `LICENSE` — Non-Commercial Research & Testing License (CC BY-NC 4.0).
