import json
import numpy as np

# Referencyjne strefy przybrzezne o wysokiej gestosci zaludnienia i upraw (AL + EP)
# (nazwa, lat_min, lat_max, lon_min, lon_max, pop_density_km2, cropland_share, primary_crops)
COASTAL_ZONES = [
    ("Florida Peninsula & Gulf Coast", 24.5, 30.8, -87.5, -79.8, 165.0, 0.28, "Citrus, Sugarcane, Vegetables"),
    ("Texas & Louisiana Gulf Coast",   25.8, 30.5, -97.8, -88.8,  95.0, 0.42, "Rice, Cotton, Soybeans, Sugarcane"),
    ("US Carolinas & Mid-Atlantic",    31.8, 37.5, -81.5, -75.0, 110.0, 0.34, "Tobacco, Soybeans, Corn, Cotton"),
    ("Yucatan Peninsula & Campeche",   18.0, 21.8, -92.5, -86.7,  48.0, 0.31, "Maize, Sorghum, Tropical Fruit"),
    ("Central America (Nicaragua/Honduras)", 11.0, 16.5, -88.0, -83.0, 62.0, 0.38, "Coffee, Bananas, Maize, Beans"),
    ("Greater Antilles (Cuba/Hispaniola/PR)", 17.5, 23.3, -85.0, -65.5, 185.0, 0.44, "Sugarcane, Coffee, Rice, Plantains"),
    ("Mexican Pacific Coast (Guerrero/Jalisco)", 15.5, 22.5, -106.0, -95.0, 58.0, 0.29, "Maize, Mango, Agave, Lime"),
]

def estimate_earth_impact(cg_lat, cg_lon, cone_90_km, vmax_kt, cold_frac_210K=0.35, min_bt_K=200.0):
    """
    Earth Impact Intelligence Engine (v4.0):
    Szacuje ryzyko dla ludnosci, opadow ekstremalnych (proxy GOES-16 IR) oraz rolnictwa
    w obrebie skalibrowanego stozka niepewnosci 90% CYCLONE GUARD.
    """
    matched_zones = []
    for name, la1, la2, lo1, lo2, pop_d, crop_s, crops in COASTAL_ZONES:
        # Margines ~1.5 stopnia wokol wybrzeza dla stozka 90%
        if (la1 - 1.5) <= cg_lat <= (la2 + 1.5) and (lo1 - 1.5) <= cg_lon <= (lo2 + 1.5):
            matched_zones.append((name, pop_d, crop_s, crops))

    # Efektywny obszar stozka niepewnosci 90% (km^2)
    cone_area_km2 = float(np.pi * (cone_90_km ** 2))

    # Proxy intensywnosci opadow (mm/24h) na podstawie glebokiej konwekcji GOES-16 IR
    # (im nizsza min_bt_K i wyzszy cold_frac_210K, tym silniejszy opad konwekcyjny)
    convective_factor = np.clip(cold_frac_210K * 1.6 + max(0.0, (220.0 - min_bt_K) / 40.0), 0.2, 2.5)
    est_rain_24h_mm = round(float(110.0 * convective_factor), 1)

    if not matched_zones:
        return {
            "exposure_regime": "OPEN_OCEAN_MARINE",
            "affected_region": "Open Ocean / Offshore",
            "conformal_cone_area_km2": round(cone_area_km2, 0),
            "estimated_peak_rain_24h_mm": est_rain_24h_mm,
            "exposed_population_est": 0,
            "exposed_cropland_km2": 0,
            "agricultural_risk_level": "NONE (Offshore)",
            "primary_crops_at_risk": "None",
        }

    # Usrednienie po dopasowanych strefach przybrzeznych (wspolczynnik 0.35 uwzglednia czesc ladowa stozka)
    land_fraction = 0.35
    avg_pop_d = float(np.mean([z[1] for z in matched_zones]))
    avg_crop_s = float(np.mean([z[2] for z in matched_zones]))
    zone_names = ", ".join([z[0] for z in matched_zones])
    crops_list = ", ".join(sorted(set(c.strip() for z in matched_zones for c in z[3].split(","))))

    exposed_pop = int(round(cone_area_km2 * land_fraction * avg_pop_d, -2))
    exposed_crop_km2 = round(cone_area_km2 * land_fraction * avg_crop_s, 1)

    # Indeks ryzyka rolniczego (wiatr + opady konwekcyjne + powierzchnia upraw)
    wind_factor = (vmax_kt / 64.0) ** 1.5
    risk_score = wind_factor * (est_rain_24h_mm / 150.0)
    if risk_score >= 1.8:
        ag_risk = "CRITICAL (Severe Wind & Flood Crop Loss)"
    elif risk_score >= 1.0:
        ag_risk = "HIGH (Significant Waterlogging & Lodging)"
    else:
        ag_risk = "MODERATE (Localized Coastal Impact)"

    return {
        "exposure_regime": "COASTAL_LANDFALL_ZONE",
        "affected_region": zone_names,
        "conformal_cone_area_km2": round(cone_area_km2, 0),
        "estimated_peak_rain_24h_mm": est_rain_24h_mm,
        "exposed_population_est": exposed_pop,
        "exposed_cropland_km2": exposed_crop_km2,
        "agricultural_risk_level": ag_risk,
        "primary_crops_at_risk": crops_list,
    }

if __name__ == "__main__":
    # Test na Huraganie Milton przed wejsciem na Floryde (27.5N, -82.7W, 115 kt, stożek 118 km, GOES cold_frac=0.88)
    res = estimate_earth_impact(cg_lat=27.5, cg_lon=-82.7, cone_90_km=118.4, vmax_kt=115.0, cold_frac_210K=0.88, min_bt_K=188.8)
    print(json.dumps(res, indent=2))
