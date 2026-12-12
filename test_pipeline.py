import os, pickle
import numpy as np

def test_unified_artifact():
    assert os.path.exists("cyclone_guard_v3_4.pkl"), "Missing model artifact"
    with open("cyclone_guard_v3_4.pkl", "rb") as f:
        art = pickle.load(f)
    assert art["version"] == "v3.5-unified"
    assert "AL" in art["basin_spread_thresholds"] and "EP" in art["basin_spread_thresholds"]
    for tau in (12, 24, 48):
        assert tau in art["horizons"]
        assert 1.0 < art["horizons"][tau]["q_90"] < 4.0

def test_reports_consistency():
    readme = open("README.md", encoding="utf-8").read()
    val_rep = open("VALIDATION_REPORT.md", encoding="utf-8").read()
    for metric in ["62.83", "89.9", "118.4", "72.2", "69.6"]:
        assert metric in readme and metric in val_rep, f"Metric {metric} mismatch across docs"
