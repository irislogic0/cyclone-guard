import os, gzip
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from satellite.goes_downloader import extract_goes_ir_features, parse_latlon

def hav_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin(np.radians(lat2 - lat1)/2)**2 + np.cos(p1)*np.cos(p2)*np.sin(np.radians(lon2 - lon1)/2)**2
    return 2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

NWP_MODELS = ["AVNO", "HWRF", "UKM2", "CMC"]
DATA_DIR = "data_atcf"

def build_multimodal_sample(years=(2022, 2023, 2024, 2025), max_steps_per_year=90):
    btrack = {}
    for y in years:
        for fn in os.listdir(DATA_DIR):
            if fn.startswith("b") and fn.endswith(f"{y}.dat.gz"):
                sid = fn[1:9].upper()
                with gzip.open(os.path.join(DATA_DIR, fn), "rt", errors="ignore") as f:
                    for line in f:
                        p = [x.strip() for x in line.split(",")]
                        if len(p) >= 9 and p[5].lstrip("-").isdigit() and int(p[5]) == 0:
                            dt = datetime.strptime(p[2], "%Y%m%d%H")
                            lat, lon = parse_latlon(p[6]), parse_latlon(p[7])
                            if dt.hour in (0, 6, 12, 18) and not np.isnan(lat) and not np.isnan(lon):
                                btrack[(sid, dt)] = (lat, lon, float(p[8]) if p[8].isdigit() else 35.0)

    candidates = []
    for y in years:
        y_cands = []
        for fn in sorted(os.listdir(DATA_DIR)):
            if fn.startswith("a") and fn.endswith(f"{y}.dat.gz"):
                sid, basin = fn[1:9].upper(), fn[1:3].upper()
                fcsts = {}
                with gzip.open(os.path.join(DATA_DIR, fn), "rt", errors="ignore") as f:
                    for line in f:
                        p = [x.strip() for x in line.split(",")]
                        if len(p) >= 8 and p[5].lstrip("-").isdigit() and int(p[5]) == 24 and p[4] in NWP_MODELS:
                            dt = datetime.strptime(p[2], "%Y%m%d%H")
                            lat, lon = parse_latlon(p[6]), parse_latlon(p[7])
                            if dt.hour in (0, 6, 12, 18) and not np.isnan(lat) and not np.isnan(lon):
                                fcsts[(dt, p[4])] = (lat, lon)
                for dt in sorted(set(k[0] for k in fcsts)):
                    if (sid, dt) not in btrack or (sid, dt + timedelta(hours=24)) not in btrack:
                        continue
                    lat0, lon0, vmax0 = btrack[(sid, dt)]
                    if lon0 < -135.0:
                        continue
                    plat, plon, _ = btrack.get((sid, dt - timedelta(hours=6)), (lat0, lon0, vmax0))
                    t_lat, t_lon, t_vmax = btrack[(sid, dt + timedelta(hours=24))]
                    pts = [fcsts[(dt, m)] for m in NWP_MODELS if (dt, m) in fcsts]
                    if len(pts) < 2:
                        continue
                    lats, lons = np.array([v[0] for v in pts]), np.array([v[1] for v in pts])
                    elat, elon = float(lats.mean()), float(lons.mean())
                    y_cands.append({
                        "SID": sid, "Year": y, "Basin": basin, "dt": dt,
                        "lat": lat0, "lon": lon0, "V_ms": vmax0 * 0.514444,
                        "dlat_6h": lat0 - plat, "dlon_6h": lon0 - plon,
                        "n_models": len(pts),
                        "ens_spread_km": float(np.mean(hav_km(lats, lons, elat, elon))),
                        "ens_lat": elat, "ens_lon": elon,
                        "true_lat": t_lat, "true_lon": t_lon,
                        "ri_24h": int((t_vmax - vmax0) >= 30.0),
                        "err_raw": float(hav_km(elat, elon, t_lat, t_lon)),
                    })
        if len(y_cands) > max_steps_per_year:
            step = max(1, len(y_cands) // max_steps_per_year)
            y_cands = y_cands[::step][:max_steps_per_year]
        candidates.extend(y_cands)

    print(f"[GOES-16] Ekstrakcja cech IR dla {len(candidates)} krokow synoptycznych (2022-2025)...")
    def worker(row):
        feats = extract_goes_ir_features(row["dt"], row["lat"], row["lon"])
        if feats and "error" not in feats:
            return {**row, **feats}
        return None

    with ThreadPoolExecutor(max_workers=8) as pool:
        enriched = [r for r in pool.map(worker, candidates) if r is not None]

    df_mm = pd.DataFrame(enriched)
    df_mm.to_csv("satellite/multimodal_goes_dataset.csv", index=False)
    return df_mm

def run_ab_experiment():
    df = build_multimodal_sample()
    print(f"[DATA] Gotowy zbior multimodalny (NWP + GOES-16 IR): N = {len(df)} krokow, {df['SID'].nunique()} burz.")

    base_feats = ["ens_spread_km", "n_models", "lat", "lon", "V_ms", "dlat_6h", "dlon_6h"]
    sat_feats = base_feats + ["min_bt_K", "mean_bt_K", "cold_frac_210K", "core_bt_std_K"]

    tr = df[df["Year"].isin([2022, 2023])].copy()
    te = df[df["Year"].isin([2024, 2025])].copy()

    rlat_a = Ridge(alpha=10.0).fit(tr[base_feats], tr["true_lat"] - tr["ens_lat"])
    rlon_a = Ridge(alpha=10.0).fit(tr[base_feats], tr["true_lon"] - tr["ens_lon"])
    err_a = hav_km(te["ens_lat"] + rlat_a.predict(te[base_feats]), te["ens_lon"] + rlon_a.predict(te[base_feats]), te["true_lat"], te["true_lon"])

    rlat_b = Ridge(alpha=15.0).fit(tr[sat_feats], tr["true_lat"] - tr["ens_lat"])
    rlon_b = Ridge(alpha=15.0).fit(tr[sat_feats], tr["true_lon"] - tr["ens_lon"])
    err_b = hav_km(te["ens_lat"] + rlat_b.predict(te[sat_feats]), te["ens_lon"] + rlon_b.predict(te[sat_feats]), te["true_lat"], te["true_lon"])

    _, p_track = stats.wilcoxon(err_b, err_a)

    mu_a, sd_a = tr[base_feats].mean(), tr[base_feats].std() + 1e-6
    clf_a = LogisticRegression(max_iter=500).fit((tr[base_feats] - mu_a)/sd_a, tr["ri_24h"])
    prob_a = clf_a.predict_proba((te[base_feats] - mu_a)/sd_a)[:, 1]

    mu_b, sd_b = tr[sat_feats].mean(), tr[sat_feats].std() + 1e-6
    clf_b = LogisticRegression(max_iter=500).fit((tr[sat_feats] - mu_b)/sd_b, tr["ri_24h"])
    prob_b = clf_b.predict_proba((te[sat_feats] - mu_b)/sd_b)[:, 1]

    print("=== EKSPERYMENT A/B (Out-of-Time 2024-2025, N = " + str(len(te)) + ") ===")
    print(f"1. Track MAE (+24h) | Raw Consensus: {te['err_raw'].mean():.2f} km")
    print(f"   - v3.5 (NWP + Synoptic only):      {err_a.mean():.2f} km")
    print(f"   - v4.0 (+ NOAA GOES-16 IR):        {err_b.mean():.2f} km (Delta = {(err_b - err_a).mean():+.2f} km, p = {p_track:.4f})")
    print(f"2. Rapid Intensification (+24h >= 30 kt, Positive rate = {te['ri_24h'].mean()*100:.1f}%):")
    print(f"   - v3.5 (Synoptic only) ROC-AUC:    {roc_auc_score(te['ri_24h'], prob_a):.3f} | Brier: {brier_score_loss(te['ri_24h'], prob_a):.4f}")
    print(f"   - v4.0 (+ GOES-16 IR)  ROC-AUC:    {roc_auc_score(te['ri_24h'], prob_b):.3f} | Brier: {brier_score_loss(te['ri_24h'], prob_b):.4f}")
