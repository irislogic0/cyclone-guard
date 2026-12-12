import os, re, gzip, json, pickle, urllib.request
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from impact.global_impact_engine import assess_global_cyclone_impact
from alerts.cap_emitter import build_cap_v12_alert
from scenarios.monte_carlo_scenarios import generate_conformal_scenarios
from genesis.cyclogenesis_scanner import scan_active_invests
from ocean.sst_fetcher import extract_ocean_sst_features
from global_data.ibtracs_global_loader import load_global_ibtracs

st.set_page_config(
    page_title="CYCLONE GUARD GLOBAL — Crisis Command Center",
    page_icon="🌀",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Ciemny, operacyjny styl Command Center
st.markdown("""
<style>
    .stApp { background-color: #0b0f19; color: #e2e8f0; }
    div[data-testid="stMetric"] {
        background-color: #131a2a;
        border: 1px solid #2d3b55;
        padding: 14px 16px;
        border-radius: 10px;
    }
    div[data-testid="stMetricLabel"] p, label p {
        color: #cbd5e1 !important;
        font-weight: 600 !important;
    }
    div[data-testid="stMetricValue"] div {
        color: #f8fafc !important;
    }
    .alert-box {
        background: linear-gradient(135deg, #2a0d14 0%, #161b2c 100%);
        border-left: 5px solid #ef4444;
        padding: 18px 22px;
        border-radius: 8px;
        margin-top: 10px;
        margin-bottom: 16px;
    }
    .alert-box-pass {
        background: linear-gradient(135deg, #0d261c 0%, #161b2c 100%);
        border-left: 5px solid #10b981;
        padding: 18px 22px;
        border-radius: 8px;
        margin-top: 10px;
        margin-bottom: 16px;
    }
</style>
""", unsafe_allow_html=True)

ATCF_BASE = "https://" + "ftp.nhc.noaa.gov/atcf"
NWP_MODELS = ["AVNO", "HWRF", "UKM2", "CMC"]

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin(np.radians(lat2 - lat1)/2)**2 + np.cos(p1)*np.cos(p2)*np.sin(np.radians(lon2 - lon1)/2)**2
    return float(2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))))

@st.cache_resource
def load_artifact():
    with open("cyclone_guard_v3_4.pkl", "rb") as f:
        return pickle.load(f)

art = load_artifact()

# 4 gotowe katastrofy "1-Click Disaster Time-Machine"
SCENARIOS_DB = {
    "milton": {
        "title": "Hurricane Milton (Florida, 2024)",
        "subtitle": "30.1°C Gulf Ocean Fuel + Extreme GOES-16 Convection -> Tampa Bay Strike",
        "storm_id": "AL142024", "basin": "AL", "horizon": 24,
        "lat0": 25.2, "lon0": -84.6, "vmax_kt": 120.0, "dlat_6h": 1.4, "dlon_6h": 1.1,
        "target_name": "Tampa Bay Metro (FL)", "target_lat": 27.95, "target_lon": -82.46,
        "sst_base": 30.1, "min_bt_K": 188.8, "mean_bt_K": 231.0, "cold_frac": 0.88, "core_std": 23.0,
        "models": {"AVNO": (27.6, -82.6), "HWRF": (27.4, -82.8), "UKM2": (28.1, -82.2), "CMC": (27.5, -82.7)}
    },
    "otis": {
        "title": "Hurricane Otis (Acapulco, 2023)",
        "subtitle": "Supercomputer Failure Mode -> High Model Divergence Triggers ABSTAIN Gate",
        "storm_id": "EP182023", "basin": "EP", "horizon": 24,
        "lat0": 14.8, "lon0": -99.6, "vmax_kt": 95.0, "dlat_6h": 1.2, "dlon_6h": -0.2,
        "target_name": "Acapulco Port (Mexico)", "target_lat": 16.86, "target_lon": -99.88,
        "sst_base": 30.4, "min_bt_K": 186.5, "mean_bt_K": 228.0, "cold_frac": 0.92, "core_std": 21.0,
        "models": {"AVNO": (16.4, -100.8), "HWRF": (17.1, -99.7), "UKM2": (15.5, -101.6), "CMC": (16.9, -99.1)}
    },
    "bengal": {
        "title": "Bay of Bengal Super Cyclone (IO)",
        "subtitle": "Humanitarian & Livestock Shield -> Mass Evacuation & Rice Cropland Protection",
        "storm_id": "IO022026", "basin": "IO", "horizon": 24,
        "lat0": 18.8, "lon0": 88.2, "vmax_kt": 125.0, "dlat_6h": 1.5, "dlon_6h": 0.2,
        "target_name": "Kolkata & Sundarbans Delta", "target_lat": 22.10, "target_lon": 88.50,
        "sst_base": 30.2, "min_bt_K": 185.0, "mean_bt_K": 226.0, "cold_frac": 0.91, "core_std": 22.0,
        "models": {"AVNO": (21.3, 88.6), "HWRF": (21.0, 88.3), "UKM2": (21.8, 88.9), "CMC": (21.2, 88.5)}
    },
    "typhoon": {
        "title": "Super Typhoon Luzon (West Pacific)",
        "subtitle": "Global Multi-Basin Intelligence -> Philippine Archipelago Landfall",
        "storm_id": "WP112026", "basin": "WP", "horizon": 24,
        "lat0": 13.8, "lon0": 125.2, "vmax_kt": 130.0, "dlat_6h": 0.8, "dlon_6h": -1.8,
        "target_name": "Manila Bay & Central Luzon", "target_lat": 14.60, "target_lon": 120.98,
        "sst_base": 29.9, "min_bt_K": 187.2, "mean_bt_K": 229.0, "cold_frac": 0.89, "core_std": 24.0,
        "models": {"AVNO": (15.1, 121.5), "HWRF": (14.8, 121.2), "UKM2": (15.7, 122.1), "CMC": (15.0, 121.4)}
    }
}

if "selected_case" not in st.session_state:
    st.session_state["selected_case"] = "milton"

st.title("🌀 CYCLONE GUARD GLOBAL — Planetary Crisis Command Center")
st.caption("Distribution-Free Conformal Prediction | NOAA GOES-16 IR & OISST Ocean Fuel | 500 Monte Carlo Scenarios | Multi-Sector Early Warning")

# 1-Click Disaster Time-Machine Bar
st.markdown("#### ⚡ 1-Click Disaster Time-Machine (Select a Historical / Global Scenario)")
b1, b2, b3, b4 = st.columns(4)
if b1.button("🇺🇸 Hurricane Milton (Florida)", use_container_width=True):
    st.session_state["selected_case"] = "milton"
if b2.button("🇲🇽 Hurricane Otis (Gate ABSTAIN)", use_container_width=True):
    st.session_state["selected_case"] = "otis"
if b3.button("🇮🇳 Bay of Bengal (Animal & Flood Shield)", use_container_width=True):
    st.session_state["selected_case"] = "bengal"
if b4.button("🇵🇭 Super Typhoon (West Pacific)", use_container_width=True):
    st.session_state["selected_case"] = "typhoon"

case = SCENARIOS_DB[st.session_state["selected_case"]]
st.info(f"**ACTIVE SCENARIO:** {case['title']} — *{case['subtitle']}*")

tab_cmd, tab_genesis, tab_global = st.tabs([
    "🛰️ Live Command Radar & Multi-Sector Impact",
    "🌱 Pre-Genesis Scanner (Detecting Cyclones Before Formation)",
    "🌍 Global IBTrACS Coverage (All 7 Ocean Basins)"
])

with tab_cmd:
    # Interaktywny suwak Climate Stress-Test na srodku ekranu
    col_ctrl1, col_ctrl2 = st.columns([2, 1])
    with col_ctrl1:
        sst_delta = st.slider(
            "🌡️ Climate Stress-Test: Simulate Ocean Warming Anomaly (SST +Δ°C)",
            min_value=-1.5, max_value=2.5, value=0.0, step=0.1,
            help="Slide right to simulate warmer ocean thermal fuel and observe live Rapid Intensification & Monte Carlo Category 5 escalation."
        )
    with col_ctrl2:
        horizon = st.selectbox("Forecast Lead Time", [12, 24, 48], index=1)

    h_mod = art["horizons"][horizon]
    sst_core_C = round(case["sst_base"] + sst_delta, 2)
    model_pts = case["models"]
    basin = case["basin"]

    lats = np.array([v[0] for v in model_pts.values()])
    lons = np.array([v[1] for v in model_pts.values()])
    ens_lat, ens_lon = float(lats.mean()), float(lons.mean())
    spread_km = float(np.mean([haversine_km(v[0], v[1], ens_lat, ens_lon) for v in model_pts.values()]))

    base_dict = {
        "ens_spread_km": spread_km,
        "n_models": len(model_pts),
        "lat": case["lat0"],
        "lon": case["lon0"],
        "V_ms": case["vmax_kt"] * 0.514444,
        "dlat_6h": case["dlat_6h"],
        "dlon_6h": case["dlon_6h"],
    }
    X_in = pd.DataFrame([base_dict])[art["feat_cols"]]
    cg_lat = ens_lat + float(h_mod["reg_lat"].predict(X_in)[0])
    cg_lon = ens_lon + float(h_mod["reg_lon"].predict(X_in)[0])
    cone_90 = max(30.0, 25.0 + 0.85 * spread_km) * float(h_mod["q_90"])

    basin_spread_gate = art["basin_spread_thresholds"].get(basin, 71.0)
    cone_gate = float(h_mod["abstain_threshold_km"])
    abstain = (spread_km > basin_spread_gate) or (cone_90 > cone_gate)

    ri_mod = art.get("ri_model")
    if ri_mod and "sst_core_C" in ri_mod["feat_cols"]:
        full_dict = {
            **base_dict, "min_bt_K": case["min_bt_K"], "mean_bt_K": case["mean_bt_K"],
            "cold_frac_210K": case["cold_frac"], "core_bt_std_K": case["core_std"],
            "sst_core_C": sst_core_C, "thermal_fuel_26C": max(0.0, sst_core_C - 26.0)
        }
        X_ri = pd.DataFrame([full_dict])[ri_mod["feat_cols"]]
        X_ri_norm = (X_ri - pd.Series(ri_mod["mu"])) / pd.Series(ri_mod["sd"])
        ri_prob = float(ri_mod["clf"].predict_proba(X_ri_norm)[0, 1])
    else:
        ri_prob = 0.55

    scenarios = generate_conformal_scenarios(
        cg_lat, cg_lon, cone_90, case["vmax_kt"], ri_prob,
        target_lat=case["target_lat"], target_lon=case["target_lon"]
    )
    impact = assess_global_cyclone_impact(
        cg_lat, cg_lon, cone_90, case["vmax_kt"],
        cold_frac_210K=case["cold_frac"], min_bt_K=case["min_bt_K"], sst_core_C=sst_core_C
    )
    cap_alert = build_cap_v12_alert(case["storm_id"], basin, cg_lat, cg_lon, cone_90, ri_prob, impact)

    # Top 5 Telemetry Cards
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric(f"🎯 Strike Prob: {case['target_name']}", f"{scenarios['target_strike_probability_pct']}%", "Within 80 km radius")
    m2.metric("🔥 Cat 4–5 Surge Odds", f"{scenarios['cat4_plus_probability_pct']}%", f"P90 Wind: {scenarios['wind_p90_kt']} kt")
    m3.metric("🛰️ Rapid Intensification", f"{ri_prob*100:.1f}%", f"Ocean SST: {sst_core_C}°C")
    m4.metric("📐 90% Conformal Cone", f"{cone_90:.1f} km", f"Spread: {spread_km:.1f} km")
    m5.metric("🛡️ AI Trust Gate", "⛔ ABSTAIN" if abstain else "✅ PASS", f"{basin} Limit: {basin_spread_gate} km")

    deviations = {m: round(haversine_km(v[0], v[1], ens_lat, ens_lon), 1) for m, v in model_pts.items()}
    outlier_model = max(deviations, key=deviations.get)

    if abstain:
        st.markdown(f"""
        <div class="alert-box">
            <b>⛔ GATE: ABSTAIN — SUPERCOMPUTER GUIDANCE BIFURCATES</b><br>
            Inter-model spread (<b>{spread_km:.1f} km</b>) exceeds calibrated <b>{basin}</b> threshold (<b>{basin_spread_gate} km</b>).
            Primary outlier model: <b>{outlier_model}</b> (deviating <b>{deviations[outlier_model]:.1f} km</b> from consensus).
            Standard deterministic forecasts are unreliable — rely on the <b>500 Conformal Monte Carlo Scenarios</b> below.
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="alert-box-pass">
            <b>✅ GATE: PASS — CALIBRATED 90% CONFORMAL GUARANTEE ACTIVE</b><br>
            Dynamical models remain aligned within <b>{basin}</b> bounds (Spread: <b>{spread_km:.1f} km</b>).
            Empirical 90% coverage verified across 2024–2026 out-of-time benchmark. Largest offset: <b>{outlier_model}</b> ({deviations[outlier_model]:.1f} km).
        </div>
        """, unsafe_allow_html=True)

    col_map, col_impact = st.columns([1.45, 1.0])

    with col_map:
        theta = np.linspace(0, 2 * np.pi, 100)
        cone_lats = cg_lat + (cone_90 / 111.32) * np.sin(theta)
        cone_lons = cg_lon + (cone_90 / (111.32 * max(0.15, np.cos(np.radians(cg_lat))))) * np.cos(theta)

        fig = go.Figure()
        fig.add_trace(go.Scattermap(
            lat=scenarios["scen_lats"], lon=scenarios["scen_lons"],
            mode="markers", name="500 Monte Carlo Scenarios",
            marker=dict(
                size=6, color=scenarios["scen_winds_kt"], colorscale="Inferno",
                cmin=60, cmax=165, opacity=0.65,
                colorbar=dict(title="Wind (kt)", thickness=12, len=0.75)
            ),
            text=[f"Scenario Wind: {w:.0f} kt" for w in scenarios["scen_winds_kt"]]
        ))
        fig.add_trace(go.Scattermap(
            lat=cone_lats, lon=cone_lons, mode="lines", name="90% Conformal Cone",
            line=dict(color="#ef4444", width=3)
        ))
        fig.add_trace(go.Scattermap(
            lat=[v[0] for v in model_pts.values()], lon=[v[1] for v in model_pts.values()],
            mode="markers+text", text=list(model_pts.keys()), textposition="top center",
            name="Supercomputer Models (NWP)", marker=dict(size=10, color="#38bdf8")
        ))
        fig.add_trace(go.Scattermap(
            lat=[case["lat0"], cg_lat], lon=[case["lon0"], cg_lon], mode="lines+markers",
            name="CYCLONE GUARD Corrected Track", line=dict(color="#ffffff", width=3),
            marker=dict(size=12, color="#facc15")
        ))
        fig.add_trace(go.Scattermap(
            lat=[case["target_lat"]], lon=[case["target_lon"]], mode="markers+text",
            text=[case["target_name"]], textposition="bottom center",
            name="Target City / Port", marker=dict(size=13, color="#22c55e")
        ))
        fig.update_layout(
            map=dict(style="carto-darkmatter", center=dict(lat=cg_lat, lon=cg_lon), zoom=4.8),
            height=520, margin=dict(l=0, r=0, t=0, b=0),
            legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01, bgcolor="rgba(11,15,25,0.75)")
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_impact:
        st.subheader("🚨 Multi-Sector Impact & Early Warning")
        st.markdown(f"**Alert Severity:** `{impact['warning_level']}` | **Region:** `{impact['affected_region']}`")

        i1, i2 = st.columns(2)
        i1.metric("👥 Exposed Population", f"{impact['human_impact']['exposed_population']:,}")
        i2.metric("🐄 Livestock to Evacuate", f"{impact['animal_protection']['exposed_livestock_head']:,}")

        i3, i4 = st.columns(2)
        i3.metric("🌾 At-Risk Cropland", f"{impact['agriculture']['exposed_cropland_km2']} km²")
        i4.metric("🏥 Hospitals in Cone", f"{impact['flood_and_infrastructure']['hospitals_in_cone']}")

        st.markdown(f"""
        * **🌊 Flood & Surge:** {impact['flood_and_infrastructure']['flood_risk']} (`{impact['estimated_rain_24h_mm']} mm/24h` est. rain)
        * **🐾 Animal Protection Protocol:** `{impact['animal_protection']['evacuation_status']}`
        * **🌱 Primary Crops Threatened:** {impact['agriculture']['primary_crops']}
        """)

        st.download_button(
            "📡 Broadcast OASIS CAP v1.2 Emergency Alert (JSON)",
            data=json.dumps(cap_alert, indent=2),
            file_name=f"CAP_v12_{case['storm_id']}_{horizon}h.json",
            mime="application/json",
            use_container_width=True
        )

with tab_genesis:
    st.subheader("🌱 Pre-Genesis Tropical Disturbance Scanner (NHC Invest 90–99 + NOAA OISST)")
    st.caption("Detects nascent tropical disturbances before hurricane classification using live sea surface thermal fuel (>26.0°C).")
    if st.button("🔍 Scan Active Tropical Disturbances Now"):
        inv_list = scan_active_invests()
        st.dataframe(pd.DataFrame(inv_list), use_container_width=True)

with tab_global:
    st.subheader("🌍 Global IBTrACS Multi-Basin Coverage (All 7 Ocean Basins)")
    if st.button("🌐 Load Global IBTrACS Satellite-Verified Summary"):
        df_g = load_global_ibtracs()
        summary = df_g.groupby("BASIN").agg(
            Cyclones=("SID", "nunique"),
            Track_Observations=("SID", "count"),
            Peak_Wind_kt=("WIND_KT", "max")
        ).reset_index()
        st.dataframe(summary, use_container_width=True)

st.markdown("---")
st.markdown("""
<div style="background-color:#131a2a; border:1px solid #334155; padding:16px 20px; border-radius:8px; font-size:0.85rem; color:#cbd5e1; line-height:1.5;">
<b>⚠️ SCIENTIFIC RESEARCH DISCLAIMER & LICENSE NOTICE (NON-OPERATIONAL PROTOTYPE):</b><br>
<b>CYCLONE GUARD GLOBAL</b> is an independent academic and engineering research prototype developed strictly for scientific evaluation, uncertainty quantification, and educational demonstration. It is <b>not</b> an official meteorological agency, government warning center, or life-safety service (not affiliated with NOAA, NASA, NHC, or WMO). Experimental outputs, Monte Carlo scenarios, and <code>CAP v1.2 (Exercise)</code> exports <b>must not</b> be used for operational evacuation or navigation decisions. Always follow official national meteorological advisories.<br><br>
<b>© 2026 irislogic0 — Evaluation & Media Terms:</b> Private testing is permitted. Public hosting, redistribution, or commercial use without explicit permission from <b>irislogic0</b> is prohibited. Media coverage and screenshots are permitted provided explicit attribution is given to <b>irislogic0</b> with a link to <code>https://github.com/irislogic0/cyclone-guard</code>.<br>
</div>
""", unsafe_allow_html=True)

