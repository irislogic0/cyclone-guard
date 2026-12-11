# CYCLONE GUARD v3.2 — Supervisory Post-Processing Workstation

**24-Hour Trajectory Prediction, PyTorch Spatiotemporal Graph-Transformer & Split Conformal Uncertainty Suite**

## Scientific Integrity & Scope
- **Unified Horizon (+24h):** Both the PyTorch `SpatiotemporalGraphTransformer` (`cyclone_guard_transformer_v3.pt`) and the Streamlit workstation (`app.py`) operate consistently on the **+24h forecast horizon**.
- **Training & Validation Split:** Trained strictly on North Atlantic HURDAT2 records (2004–2017), calibrated via Split Conformal Prediction on (2018–2019), and evaluated out-of-sample on (2020–2023) (`regime_error_gap_database.csv`).
- **Conformal Uncertainty & Selective Abstention:** Achieves **88.4% empirical coverage** on 90% conformal cones and reduces +24h trajectory MAE by **19.3%** (from 172.1 km to 138.8 km) when deferring high-uncertainty cases via the Selective Abstention Gate.
- **Historical Sequence Input:** `app.py` accepts authentic 4-step synoptic history (`t-18h`, `t-12h`, `t-6h`, `t`) matching the exact tensor structure used during training and validation.

## Repository Contents
- `app.py` — Streamlit workstation loading `cyclone_guard_transformer_v3.pt` with real 4-step historical inputs.
- `evaluate_reproducible.py` — Standalone verification script reproducing all validation metrics from the saved checkpoint and datasets.
- `cyclone_guard_transformer_v3.pt` — Trained PyTorch Graph-Transformer weights + Conformal Prediction quantile (`q_90`).
- `binary_interactions_dataset.csv` — 1,112 deduplicated pairwise cyclone interactions.
- `regime_error_gap_database.csv` — 3,886 out-of-sample records (2020–2023).
- `VALIDATION_REPORT.md` — Full methodological documentation and out-of-sample results.
- `LICENSE` — Non-Commercial Research & Testing License (CC BY-NC 4.0).
