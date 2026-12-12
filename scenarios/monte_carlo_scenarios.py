import numpy as np

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin(np.radians(lat2 - lat1)/2)**2 + np.cos(p1)*np.cos(p2)*np.sin(np.radians(lon2 - lon1)/2)**2
    return 2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

def generate_conformal_scenarios(
    cg_lat, cg_lon, cone_90_km, vmax_kt, ri_prob,
    target_lat=None, target_lon=None, strike_radius_km=80.0,
    n_scenarios=500, seed=42
):
    rng = np.random.default_rng(seed)
    sigma_km = cone_90_km / 2.146
    dx_km = rng.normal(0.0, sigma_km, size=n_scenarios)
    dy_km = rng.normal(0.0, sigma_km, size=n_scenarios)
    scen_lats = cg_lat + (dy_km / 111.32)
    cos_lat = max(0.15, np.cos(np.radians(cg_lat)))
    scen_lons = cg_lon + (dx_km / (111.32 * cos_lat))

    ri_occurs = rng.random(n_scenarios) < ri_prob
    wind_deltas = np.where(ri_occurs, rng.uniform(30.0, 48.0, size=n_scenarios), rng.normal(0.0, 10.0, size=n_scenarios))
    scen_winds_kt = np.clip(vmax_kt + wind_deltas, 25.0, 175.0)
    cat4_plus_prob = float(np.mean(scen_winds_kt >= 113.0))

    strike_prob = None
    if target_lat is not None and target_lon is not None:
        dists = haversine_km(scen_lats, scen_lons, target_lat, target_lon)
        strike_prob = round(float(np.mean(dists <= strike_radius_km) * 100.0), 1)

    return {
        "n_scenarios": n_scenarios,
        "conformal_cone_90_km": round(cone_90_km, 1),
        "wind_p10_kt": round(float(np.percentile(scen_winds_kt, 10)), 1),
        "wind_median_kt": round(float(np.median(scen_winds_kt)), 1),
        "wind_p90_kt": round(float(np.percentile(scen_winds_kt, 90)), 1),
        "cat4_plus_probability_pct": round(cat4_plus_prob * 100.0, 1),
        "target_strike_probability_pct": strike_prob,
        "scen_lats": scen_lats.tolist(),
        "scen_lons": scen_lons.tolist(),
        "scen_winds_kt": scen_winds_kt.tolist(),
    }
