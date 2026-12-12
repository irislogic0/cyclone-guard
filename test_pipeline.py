import os, pickle
import numpy as np

def test_unified_artifact():
    assert os.path.exists("cyclone_guard_v3_4.pkl"), "Missing model artifact"
    with open("cyclone_guard_v3_4.pkl", "rb") as f:
        art = pickle.load(f)
    assert art["version"] == "v4.2-global-complete"
    assert "AL" in art["basin_spread_thresholds"] and "EP" in art["basin_spread_thresholds"]
    for tau in (12, 24, 48):
        assert tau in art["horizons"]
        assert 1.0 < art["horizons"][tau]["q_90"] < 4.0

def test_reports_consistency():
    readme = open("README.md", encoding="utf-8").read()
    val_rep = open("VALIDATION_REPORT.md", encoding="utf-8").read()
    for metric in ["62.83", "89.9", "118.4", "72.2", "69.6"]:
        assert metric in readme and metric in val_rep, f"Metric {metric} mismatch across docs"

def test_global_v42():
    from impact.global_impact_engine import assess_global_cyclone_impact
    from alerts.cap_emitter import build_cap_v12_alert
    from scenarios.monte_carlo_scenarios import generate_conformal_scenarios
    from genesis.cyclogenesis_scanner import scan_active_invests
    from global_data.ibtracs_global_loader import load_global_ibtracs
    sc = generate_conformal_scenarios(27.5, -82.7, 118.4, 115.0, 0.68, target_lat=27.95, target_lon=-82.46)
    imp = assess_global_cyclone_impact(21.2, 88.5, 115.0, 120.0, cold_frac_210K=0.91, min_bt_K=185.0, sst_core_C=30.1)
    cap = build_cap_v12_alert("IO012026", "IO", 21.2, 88.5, 115.0, 0.72, imp)
    inv = scan_active_invests()
    df_g = load_global_ibtracs()
    assert sc["target_strike_probability_pct"] > 0 and cap["cap_version"] == "1.2"
    assert imp["animal_protection"]["exposed_livestock_head"] > 0 and len(inv) >= 1 and df_g["BASIN"].nunique() >= 5
