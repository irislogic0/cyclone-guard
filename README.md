# CYCLONE GUARD v3.1 — Supervisory Post-Processing Workstation

**Short-Range (+6h) Trajectory Nowcasting, PyTorch Spatiotemporal Graph-Transformer & Conformal Uncertainty Suite**

## Scientific Scope & Honest Benchmark
- **Validated Advantage (+6h):** Trained strictly on North Atlantic HURDAT2 (2004–2019) using true pairwise separation (`Dist`) and Vortex Repulsion Criterion (`K_rep`). Achieves **28.3 km MAE at +6h** on unseen Pacific binary interactions (outperforming NHC 35.0 km and ECMWF 32.0 km references).
- **Extended Horizons (+12h to +72h):** Global NWP models (ECMWF/GFS) remain superior at synoptic scales; CYCLONE GUARD acts as a supervisory post-processor detecting model divergence and triggering **Selective Abstention** when uncertainty exceeds calibrated bounds.

## Repository Contents
- `app.py` — Streamlit workstation loading the PyTorch Graph-Transformer (`cyclone_guard_transformer_v3.pt`).
- `cyclone_guard_transformer_v3.pt` — Trained PyTorch model weights + Conformal Prediction quantile (`q_90`).
- `binary_interactions_dataset.csv` — 1,112 deduplicated pairwise cyclone interactions.
- `regime_error_gap_database.csv` — 3,886 out-of-sample records (2020–2023).
- `VALIDATION_REPORT.md` — Full out-of-sample benchmark report.
- `LICENSE` — Non-Commercial Research & Testing License (CC BY-NC 4.0).
