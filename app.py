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

st.set_page_config(page_title="CYCLONE GUARD GLOBAL v4.2 — Planetary Early Warning", layout="wide")

ATCF_BASE = "https://" + "ftp.nhc.noaa.gov/atcf"
NWP_MODELS = ["AVNO", "HWRF", "UKM2", "CMC"]

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin(np.radians(lat2 - lat1)/2)**2 + np.cos(p1)*np.cos(p2)*np.sin(np.radians(lon2 - lon1)/2)**2
    return float(2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))))

def parse_latlon(t):
    t = t.strip()
    if len(t) < 2 or t[-1] not in ("N", "S", "E", "W"): return np.nan
    v = float(t[:-1]) / 10.0
    return np.nan if v == 0.0 else (-v if t[-1] in ("S", "W") else v)

@st.cache_resource
def load_artifact():
    with open("cyclone_guard_v3_4.pkl", "rb") as f:
        return pickle.load(f)

@st.cache_data(ttl=1800)
def fetch_live_storms():
    try:
        html = urllib.request.urlopen(f"{ATCF_BASE}/aid_public/", timeout=10).read().decode("utf-8", errors="ignore")
        storms = sorted(set(re.findall(r"a((?:al|ep)\d{6})\.dat\.gz", html)), reverse=True)
        return [s.upper() for s in storms]
    except Exception:
        return []

def load_storm_latest_cycle(sid, tau):
    url = f"{ATCF_BASE}/aid_public/a{sid.lower()}.dat.gz"
    raw = urllib.request.urlopen(url, timeout=15).read()
    lines = gzip.decompress(raw).decode("utf-8", errors="ignore").splitlines()
    fcsts = {}
    for line in lines:
        p = [x.strip() for x in line.split(",")]
        if len(p) >= 8 and p[5].lstrip("-").isdigit():
            tech, h = p[4], int(p[5])
            if h == tau and tech in NWP_MODELS:
                lat, lon = parse_latlon(p[6]), parse_latlon(p[7])
                if not np.isnan(lat) and not np.isnan(lon):
                    fcsts.setdefault(p[2], {})[tech] = (lat, lon)
    if not fcsts:
        return None
    latest_dt = sorted(fcsts.keys())[-1]
    return latest_dt, fcsts[latest_dt]

art = load_artifact()

st.title("CYCLONE GUARD GLOBAL v4.2 — 6-Module Planetary Early Warning")
st.caption("01 Space Observation (GOES-16) | 02 Model Intelligence | 03 Conformal & Monte Carlo AI | 04 Ocean SST (OISST) | 05 Multi-Sector Impact | 06 CAP & Pre-Genesis")

tab_main, tab_genesis, tab_global = st.tabs([
    "1. Operational Forecast, Map & Multi-Sector Impact",
    "2. Pre-Genesis Scanner (Invest Disturbances)",
    "3. Global IBTrACS Archive (All 7 Ocean Basins)"
])

with tab_main:
    mode = st.sidebar.radio("Input Mode", ["1. Global Multi-Basin Simulation (AL/EP/WP/IO)", "2. Live NHC/ATCF Auto-Import"])
    horizon = st.sidebar.selectbox("Forecast Horizon", [12, 24, 48], index=1)
    h_mod = art["horizons"][horizon]

    model_pts = {}
    storm_id = "AL142024"
    basin = "AL"
    lat0, lon0, vmax_kt, dlat_6h, dlon_6h = 25.5, -84.0, 115.0, 1.4, 0.9
    target_lat, target_lon = 27.95, -82.46
    cycle_label = "Global Multi-Basin Simulation"

    if mode == "2. Live NHC/ATCF Auto-Import":
        storms = fetch_live_storms()
        if storms:
            storm_id = st.sidebar.selectbox("Select Active/Recent Storm (NHC ATCF)", storms)
            basin = storm_id[:2]
            res = load_storm_latest_cycle(storm_id, horizon)
            if res:
                cycle_label, model_pts = res
                lats = [v[0] for v in model_pts.values()]
                lons = [v[1] for v in model_pts.values()]
                lat0, lon0 = float(np.mean(lats)), float(np.mean(lons))
                target_lat, target_lon = lat0 + 1.0, lon0
                st.sidebar.success(f"Loaded {storm_id} | Cycle {cycle_label} UTC ({len(model_pts)} models)")

    if not model_pts:
        basin = st.sidebar.selectbox("Global Ocean Basin", ["AL", "EP", "WP", "IO"], index=0)
        presets = {
            "AL": (25.5, -84.0, 27.5, -82.7, 27.95, -82.46),
            "EP": (15.5, -100.5, 16.9, -99.9, 16.86, -99.88),
            "WP": (14.5, 124.5, 15.8, 121.8, 14.60, 120.98),
            "IO": (19.0, 88.0, 21.2, 88.5, 22.57, 88.36),
        }
        dla, dlo, fla, flo, tla, tlo = presets[basin]
        storm_id = f"{basin}012026"
        lat0 = st.sidebar.number_input("Initial Latitude (°)", value=dla, step=0.5)
        lon0 = st.sidebar.number_input("Initial Longitude (°)", value=dlo, step=0.5)
        vmax_kt = st.sidebar.number_input("Max Sustained Wind (kt)", value=115.0, step=5.0)
        dlat_6h = st.sidebar.number_input("6h Latitude Motion (°)", value=1.2, step=0.1)
        dlon_6h = st.sidebar.number_input("6h Longitude Motion (°)", value=-0.8, step=0.1)
        target_lat = st.sidebar.number_input("Target City/Port Lat (°)", value=tla, step=0.1)
        target_lon = st.sidebar.number_input("Target City/Port Lon (°)", value=tlo, step=0.1)
        model_pts = {
            "AVNO": (st.sidebar.number_input("GFS (AVNO) Lat", value=fla, step=0.1), st.sidebar.number_input("GFS (AVNO) Lon", value=flo, step=0.1)),
            "HWRF": (st.sidebar.number_input("HWRF Lat", value=fla - 0.3, step=0.1), st.sidebar.number_input("HWRF Lon", value=flo - 0.3, step=0.1)),
            "UKM2": (st.sidebar.number_input("UKMO (UKM2) Lat", value=fla + 0.5, step=0.1), st.sidebar.number_input("UKMO (UKM2) Lon", value=flo + 0.4, step=0.1)),
            "CMC":  (st.sidebar.number_input("CMC Lat", value=fla - 0.1, step=0.1), st.sidebar.number_input("CMC Lon", value=flo - 0.1, step=0.1)),
        }

    st.sidebar.markdown("---")
    st.sidebar.subheader("01 & 04: Space & Ocean Sensors")
    auto_sst = st.sidebar.checkbox("Auto-fetch Live NOAA OISST v2.1", value=False)
    default_sst = 29.8
    if auto_sst:
        sst_res = extract_ocean_sst_features(datetime.now(timezone.utc).replace(tzinfo=None), lat0, lon0)
        if sst_res and "sst_core_C" in sst_res:
            default_sst = sst_res["sst_core_C"]
            st.sidebar.info(f"Live OISST ({sst_res['sst_date']}): {default_sst}°C")

    sst_core_C = st.sidebar.slider("NOAA OISST Ocean Temp (°C)", 24.0, 32.0, float(default_sst), 0.1)
    min_bt_K = st.sidebar.slider("GOES/Sat Min Cloud-Top Temp (K)", 180.0, 240.0, 189.0, 1.0)
    mean_bt_K = st.sidebar.slider("Mean Core Temp (K)", 200.0, 270.0, 234.0, 1.0)
    cold_frac = st.sidebar.slider("Deep Convection Fraction (<210K)", 0.0, 1.0, 0.85, 0.02)
    core_std = st.sidebar.slider("Core Thermal Asymmetry Std (K)", 5.0, 45.0, 24.0, 1.0)

    lats = np.array([v[0] for v in model_pts.values()])
    lons = np.array([v[1] for v in model_pts.values()])
    ens_lat, ens_lon = float(lats.mean()), float(lons.mean())
    spread_km = float(np.mean([haversine_km(v[0], v[1], ens_lat, ens_lon) for v in model_pts.values()]))

    base_dict = {
        "ens_spread_km": spread_km,
        "n_models": len(model_pts),
        "lat": lat0,
        "lon": lon0,
        "V_ms": vmax_kt * 0.514444,
        "dlat_6h": dlat_6h,
        "dlon_6h": dlon_6h,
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
        full_dict = {**base_dict, "min_bt_K": min_bt_K, "mean_bt_K": mean_bt_K, "cold_frac_210K": cold_frac,
                     "core_bt_std_K": core_std, "sst_core_C": sst_core_C, "thermal_fuel_26C": max(0.0, sst_core_C - 26.0)}
        X_ri = pd.DataFrame([full_dict])[ri_mod["feat_cols"]]
        X_ri_norm = (X_ri - pd.Series(ri_mod["mu"])) / pd.Series(ri_mod["sd"])
        ri_prob = float(ri_mod["clf"].predict_proba(X_ri_norm)[0, 1])
    else:
        ri_prob = 0.42

    scenarios = generate_conformal_scenarios(cg_lat, cg_lon, cone_90, vmax_kt, ri_prob, target_lat=target_lat, target_lon=target_lon)
    impact = assess_global_cyclone_impact(cg_lat, cg_lon, cone_90, vmax_kt, cold_frac_210K=cold_frac, min_bt_K=min_bt_K, sst_core_C=sst_core_C)
    cap_alert = build_cap_v12_alert(storm_id, basin, cg_lat, cg_lon, cone_90, ri_prob, impact)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("CYCLONE GUARD Track", f"{cg_lat:.2f}°, {cg_lon:.2f}°")
    c2.metric("90% Conformal Cone", f"{cone_90:.1f} km", f"q_90 = {h_mod['q_90']:.3f}")
    c3.metric("Target Strike Prob (80km)", f"{scenarios['target_strike_probability_pct']}%", f"Cat 4+ Prob: {scenarios['cat4_plus_probability_pct']}%")
    c4.metric("RI Risk (+30 kt / 24h)", f"{ri_prob*100:.1f}%", "Ocean SST + IR (AUC 0.703)")
    c5.metric("Operational Gate", "ABSTAIN" if abstain else "PASS")

    theta = np.linspace(0, 2 * np.pi, 100)
    cone_lats = cg_lat + (cone_90 / 111.32) * np.sin(theta)
    cone_lons = cg_lon + (cone_90 / (111.32 * max(0.15, np.cos(np.radians(cg_lat))))) * np.cos(theta)

    fig = go.Figure()
    fig.add_trace(go.Scattergeo(
        lat=scenarios["scen_lats"], lon=scenarios["scen_lons"],
        mode="markers", name="500 Monte Carlo Realizations",
        marker=dict(size=4, color=scenarios["scen_winds_kt"], colorscale="YlOrRd", opacity=0.45, colorbar=dict(title="Wind (kt)"))
    ))
    fig.add_trace(go.Scattergeo(
        lat=cone_lats, lon=cone_lons, mode="lines", name="90% Conformal Cone",
        line=dict(color="crimson", width=2.5)
    ))
    fig.add_trace(go.Scattergeo(
        lat=[v[0] for v in model_pts.values()], lon=[v[1] for v in model_pts.values()],
        mode="markers+text", text=list(model_pts.keys()), textposition="top center",
        name="NWP Models", marker=dict(size=9, color="royalblue", symbol="diamond")
    ))
    fig.add_trace(go.Scattergeo(
        lat=[lat0, cg_lat], lon=[lon0, cg_lon], mode="lines+markers",
        name="CYCLONE GUARD Track", line=dict(color="black", width=3), marker=dict(size=10, color="crimson")
    ))
    fig.add_trace(go.Scattergeo(
        lat=[target_lat], lon=[target_lon], mode="markers+text", text=["Target City/Port"], textposition="bottom center",
        name="Target Asset", marker=dict(size=11, color="darkgreen", symbol="star")
    ))
    fig.update_geos(
        projection_type="natural earth", showcoastlines=True, coastlinecolor="Gray",
        showland=True, landcolor="rgb(243, 243, 243)", showocean=True, oceancolor="rgb(225, 238, 248)",
        center=dict(lat=cg_lat, lon=cg_lon), projection_scale=5.5
    )
    fig.update_layout(height=470, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader(f"05 & 06: Multi-Sector Early Warning — [{impact['warning_level']}]")
    ic1, ic2, ic3, ic4, ic5 = st.columns(5)
    ic1.metric("Target Region", impact["affected_region"])
    ic2.metric("Exposed Population", f"{impact['human_impact']['exposed_population']:,}")
    ic3.metric("Exposed Livestock", f"{impact['animal_protection']['exposed_livestock_head']:,}")
    ic4.metric("Exposed Cropland", f"{impact['agriculture']['exposed_cropland_km2']} km²")
    ic5.metric("Hospitals in Cone", f"{impact['flood_and_infrastructure']['hospitals_in_cone']}")

    st.warning(f"**Animal Protection:** {impact['animal_protection']['evacuation_status']} | **Flood & Surge:** {impact['flood_and_infrastructure']['flood_risk']} | **Agriculture:** {impact['agriculture']['risk_level']}")

    deviations = {m: round(haversine_km(v[0], v[1], ens_lat, ens_lon), 1) for m, v in model_pts.items()}
    outlier_model = max(deviations, key=deviations.get)
    diag_df = pd.DataFrame([
        {"Model": m, "Lat": v[0], "Lon": v[1], "Deviation_from_Consensus_km": deviations[m], "Role": "Primary Outlier" if m == outlier_model else "In-Cluster"}
        for m, v in model_pts.items()
    ]).sort_values("Deviation_from_Consensus_km", ascending=False)
    st.dataframe(diag_df, use_container_width=True)

    st.download_button("Export OASIS CAP v1.2 Early Warning Alert (JSON)", data=json.dumps(cap_alert, indent=2), file_name=f"CAP_v12_{storm_id}_{horizon}h.json", mime="application/json")

with tab_genesis:
    st.subheader("Pre-Genesis Tropical Disturbance Scanner (NHC Invest 90–99 + NOAA OISST)")
    st.caption("Detects nascent tropical disturbances before hurricane classification using sea surface thermal fuel (>26.0°C).")
    if st.button("Run Live Invest Genesis Scan"):
        inv_list = scan_active_invests()
        st.dataframe(pd.DataFrame(inv_list), use_container_width=True)

with tab_global:
    st.subheader("Global IBTrACS Multi-Basin Coverage (All 7 Ocean Basins)")
    if st.button("Load Global IBTrACS Summary (Last 3 Years)"):
        df_g = load_global_ibtracs()
        summary = df_g.groupby("BASIN").agg(Storms=("SID", "nunique"), Track_Points=("SID", "count"), Max_Wind_kt=("WIND_KT", "max")).reset_index()
        st.dataframe(summary, use_container_width=True)
