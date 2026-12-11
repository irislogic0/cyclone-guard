# CYCLONE GUARD v2.1 — Meteorological Station Workstation
**Physics-Gated Early Warning System for Tropical Cyclone Track Bifurcation & Multi-Horizon Synoptic Guidance (+6h to +72h)**

## System Architecture
* **Physics-Gated Mixture of Experts:** Combines a sequential neural network (MLP) and Random Forest gated by the **Vortex Repulsion Criterion ($K_{rep}$)**, reducing 6h trajectory error by **10.1%** and 12h error by **7.3%** during binary vortex interactions.
* **Multi-Source Telemetry Fusion:** Integrates NHC/NOAA best-track records, ECMWF ERA5 boundary-layer reanalysis, marine telemetry, and error cone radius calibration.
* **Operational GIS / EOC Export:** Generates standardized 72-hour guidance CSV bulletins for civil defense and agricultural ministries.

## Repository Contents
* `app.py` — Synoptic Workstation web application (Streamlit).
* `cyclone_guard_threat_map.html` — Standalone interactive threat and exposure map.
* `requirements.txt` — Python dependencies.
* `LICENSE` — Non-Commercial Research & Testing License (CC BY-NC 4.0).
