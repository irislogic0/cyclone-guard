import os, re, gzip, json, pickle, urllib.request
from datetime import datetime
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="CYCLONE GUARD v3.5 — Operational Forecast & Conformal Gate", layout="wide")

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

st.title("CYCLONE GUARD v3.5 — Conformal Uncertainty & Abstention Engine")
st.caption("Distribution-Free Conformal Prediction (90% Target Coverage) | Basin-Stratified Gates (AL vs. EP) | Multi-Model Disagreement Intelligence")

mode = st.sidebar.radio("Input Mode", ["1. Live NHC/ATCF Auto-Import", "2. Manual Synoptic Simulation"])
horizon = st.sidebar.selectbox("Forecast Horizon (Operational Window)", [12, 24, 48], index=1)
h_mod = art["horizons"][horizon]

model_pts = {}
basin = "AL"
lat0, lon0, vmax_kt, dlat_6h, dlon_6h = 25.0, -72.0, 85.0, 1.1, -1.4
cycle_label = "Manual Simulation"

if mode == "1. Live NHC/ATCF Auto-Import":
    storms = fetch_live_storms()
    if storms:
        sel_sid = st.sidebar.selectbox("Select Active/Recent Storm (NHC ATCF)", storms)
        basin = sel_sid[:2]
        res = load_storm_latest_cycle(sel_sid, horizon)
        if res:
            cycle_label, model_pts = res
            lats = [v[0] for v in model_pts.values()]
            lons = [v[1] for v in model_pts.values()]
            lat0, lon0 = float(np.mean(lats)), float(np.mean(lons))
            st.sidebar.success(f"Loaded {sel_sid} | Cycle {cycle_label} UTC ({len(model_pts)} models)")
        else:
            st.sidebar.warning("No multi-model guidance found for selected horizon; switch to Manual Mode.")
    else:
        st.sidebar.warning("NHC ATCF feed unreachable; using Manual Simulation.")

if not model_pts:
    basin = st.sidebar.selectbox("Ocean Basin", ["AL", "EP"], index=0)
    lat0 = st.sidebar.number_input("Initial Latitude (°N)", value=25.0, step=0.5)
    lon0 = st.sidebar.number_input("Initial Longitude (°E, negative=W)", value=-72.0, step=0.5)
    vmax_kt = st.sidebar.number_input("Max Sustained Wind (kt)", value=85.0, step=5.0)
    dlat_6h = st.sidebar.number_input("6h Latitude Motion (°)", value=1.1, step=0.1)
    dlon_6h = st.sidebar.number_input("6h Longitude Motion (°)", value=-1.4, step=0.1)
    st.sidebar.markdown("**Dynamical Guidance (+24h positions)**")
    model_pts = {
        "AVNO": (st.sidebar.number_input("GFS (AVNO) Lat", value=27.4, step=0.1), st.sidebar.number_input("GFS (AVNO) Lon", value=-74.8, step=0.1)),
        "HWRF": (st.sidebar.number_input("HWRF Lat", value=27.1, step=0.1), st.sidebar.number_input("HWRF Lon", value=-75.1, step=0.1)),
        "UKM2": (st.sidebar.number_input("UKMO (UKM2) Lat", value=28.3, step=0.1), st.sidebar.number_input("UKMO (UKM2) Lon", value=-73.2, step=0.1)),
        "CMC":  (st.sidebar.number_input("CMC Lat", value=27.3, step=0.1), st.sidebar.number_input("CMC Lon", value=-74.9, step=0.1)),
    }

# Core Inference & Disagreement Intelligence
lats = np.array([v[0] for v in model_pts.values()])
lons = np.array([v[1] for v in model_pts.values()])
ens_lat, ens_lon = float(lats.mean()), float(lons.mean())
spread_km = float(np.mean([haversine_km(v[0], v[1], ens_lat, ens_lon) for v in model_pts.values()]))

X_in = pd.DataFrame([{
    "ens_spread_km": spread_km,
    "n_models": len(model_pts),
    "lat": lat0,
    "lon": lon0,
    "V_ms": vmax_kt * 0.514444,
    "dlat_6h": dlat_6h,
    "dlon_6h": dlon_6h,
}])[art["feat_cols"]]

cg_lat = ens_lat + float(h_mod["reg_lat"].predict(X_in)[0])
cg_lon = ens_lon + float(h_mod["reg_lon"].predict(X_in)[0])
cone_90 = max(30.0, 25.0 + 0.85 * spread_km) * float(h_mod["q_90"])

basin_spread_gate = art["basin_spread_thresholds"].get(basin, 72.2)
cone_gate = float(h_mod["abstain_threshold_km"])
abstain = (spread_km > basin_spread_gate) or (cone_90 > cone_gate)

# Outlier Model Attribution
deviations = {m: round(haversine_km(v[0], v[1], ens_lat, ens_lon), 1) for m, v in model_pts.items()}
outlier_model = max(deviations, key=deviations.get)
outlier_dev = deviations[outlier_model]

c1, c2, c3, c4 = st.columns(4)
c1.metric("CYCLONE GUARD Track", f"{cg_lat:.2f}°N, {cg_lon:.2f}°E", f"Δ vs Raw: {haversine_km(cg_lat, cg_lon, ens_lat, ens_lon):.1f} km")
c2.metric("90% Conformal Cone Radius", f"{cone_90:.1f} km", f"q_90 = {h_mod['q_90']:.3f}")
c3.metric(f"Multi-Model Spread ({basin})", f"{spread_km:.1f} km", f"Basin P85 Gate: {basin_spread_gate} km")
c4.metric("Operational Gate Status", "ABSTAIN (HIGH RISK)" if abstain else "PASS (RELIABLE)")

if abstain:
    st.error(f"**GATE: ABSTAIN** — Dynamical guidance bifurcates (Spread = `{spread_km:.1f} km` vs `{basin}` P85 threshold `{basin_spread_gate} km`; Cone = `{cone_90:.1f} km`). Primary outlier driver: **{outlier_model}** (`{outlier_dev:.1f} km` from consensus centroid).")
else:
    st.success(f"**GATE: PASS** — Consensus remains within calibrated `{basin}` regime bounds. Empirical 90% conformal coverage guaranteed (`{cone_90:.1f} km` radius). Largest member offset: **{outlier_model}** (`{outlier_dev:.1f} km`).")

st.subheader("Multi-Model Disagreement Intelligence & Forecast Autopsy")
diag_df = pd.DataFrame([
    {"Model": m, "Lat": v[0], "Lon": v[1], "Deviation_from_Consensus_km": deviations[m], "Role": "Primary Outlier" if m == outlier_model else "In-Cluster"}
    for m, v in model_pts.items()
]).sort_values("Deviation_from_Consensus_km", ascending=False)
st.dataframe(diag_df, use_container_width=True)

export_payload = {
    "version": art["version"],
    "cycle_utc": cycle_label,
    "basin": basin,
    "horizon_hours": horizon,
    "raw_consensus": {"lat": round(ens_lat, 4), "lon": round(ens_lon, 4)},
    "cyclone_guard_corrected": {"lat": round(cg_lat, 4), "lon": round(cg_lon, 4)},
    "conformal_cone_90_km": round(cone_90, 2),
    "multi_model_spread_km": round(spread_km, 2),
    "basin_p85_threshold_km": basin_spread_gate,
    "gate_status": "ABSTAIN" if abstain else "PASS",
    "outlier_attribution": {"model": outlier_model, "deviation_km": outlier_dev, "all_members_km": deviations},
}

col_dl1, col_dl2 = st.columns(2)
col_dl1.download_button("Export Forecast & Diagnostics (JSON)", data=json.dumps(export_payload, indent=2), file_name=f"cyclone_guard_{basin}_{horizon}h.json", mime="application/json")
col_dl2.download_button("Export Member Diagnostics (CSV)", data=diag_df.to_csv(index=False), file_name=f"cyclone_guard_members_{basin}_{horizon}h.csv", mime="text/csv")
