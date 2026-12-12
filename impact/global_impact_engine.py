import numpy as np

GLOBAL_COASTAL_ZONES = [
    ("Florida Peninsula & Gulf Coast", "AL", 24.5, 30.8, -87.5, -79.8, 165.0,  42.0, 0.28, 0.45, 1.35, "Citrus, Sugarcane, Vegetables"),
    ("Texas & Louisiana Gulf Coast",   "AL", 25.8, 30.5, -97.8, -88.8,  95.0,  68.0, 0.42, 0.32, 1.40, "Rice, Cotton, Soybeans, Sugarcane"),
    ("US Carolinas & Mid-Atlantic",    "AL", 31.8, 37.5, -81.5, -75.0, 110.0,  85.0, 0.34, 0.38, 1.20, "Tobacco, Soybeans, Corn, Poultry"),
    ("Greater Antilles (Cuba/PR/Hisp)", "AL", 17.5, 23.3, -85.0, -65.5, 185.0,  75.0, 0.44, 0.40, 1.25, "Sugarcane, Coffee, Rice, Plantains"),
    ("Mexican Pacific Coast",          "EP", 15.5, 22.5, -106.0, -95.0, 58.0,  52.0, 0.29, 0.22, 1.10, "Maize, Mango, Agave, Lime"),
    ("Philippines (Luzon & Visayas)",  "WP", 10.0, 18.5, 119.5, 126.5, 340.0, 145.0, 0.46, 0.55, 1.45, "Rice, Coconut, Corn, Bananas"),
    ("Taiwan & SE China Coast",        "WP", 21.8, 26.5, 117.0, 122.2, 520.0, 190.0, 0.38, 0.75, 1.30, "Rice, Tea, Vegetables, Aquaculture"),
    ("Bay of Bengal (Bengal/Odisha)",  "IO", 18.5, 23.0,  84.5,  92.2, 780.0, 260.0, 0.62, 0.48, 1.65, "Rice, Jute, Pulses, Fisheries"),
]

def assess_global_cyclone_impact(cg_lat, cg_lon, cone_90_km, vmax_kt, cold_frac_210K=0.45, min_bt_K=198.0, sst_core_C=28.5):
    matched = [z for z in GLOBAL_COASTAL_ZONES if (z[2] - 1.5) <= cg_lat <= (z[3] + 1.5) and (z[4] - 1.5) <= cg_lon <= (z[5] + 1.5)]
    cone_area_km2 = float(np.pi * (cone_90_km ** 2))
    conv_factor = np.clip(cold_frac_210K * 1.6 + max(0.0, (220.0 - min_bt_K) / 40.0), 0.25, 2.5)
    sst_boost = 1.0 + max(0.0, (sst_core_C - 26.5) * 0.08)
    est_rain_24h_mm = round(float(110.0 * conv_factor * sst_boost), 1)

    if not matched:
        return {
            "warning_level": "MARINE_ADVISORY", "exposure_regime": "OPEN_OCEAN",
            "affected_region": "Open Ocean / Maritime Shipping Lanes", "estimated_rain_24h_mm": est_rain_24h_mm,
            "human_impact": {"exposed_population": 0, "conformal_cone_area_km2": round(cone_area_km2, 0)},
            "animal_protection": {"exposed_livestock_head": 0, "evacuation_status": "NOT_REQUIRED"},
            "agriculture": {"exposed_cropland_km2": 0, "risk_level": "NONE", "primary_crops": "None"},
            "flood_and_infrastructure": {"flood_risk": "NONE", "hospitals_in_cone": 0},
        }

    eff_land_km2 = cone_area_km2 * 0.35
    exposed_pop = int(round(eff_land_km2 * float(np.mean([m[6] for m in matched])), -2))
    exposed_livestock = int(round(eff_land_km2 * float(np.mean([m[7] for m in matched])), -2))
    exposed_cropland_km2 = round(eff_land_km2 * float(np.mean([m[8] for m in matched])), 1)
    hospitals_at_risk = max(1, int(round((eff_land_km2 / 1000.0) * float(np.mean([m[9] for m in matched])))))
    surge_flood_idx = ((vmax_kt / 64.0) ** 1.4) * (est_rain_24h_mm / 150.0) * float(np.mean([m[10] for m in matched]))

    if surge_flood_idx >= 1.8:
        warn_lvl, flood_lvl, animal_status, ag_lvl = "RED_EMERGENCY_EVACUATION", "EXTREME (Catastrophic Surge & Flash Flooding)", "IMMEDIATE_LIVESTOCK_EVACUATION_TO_HIGH_GROUND", "CRITICAL (Severe Crop Destruction)"
    elif surge_flood_idx >= 1.0:
        warn_lvl, flood_lvl, animal_status, ag_lvl = "ORANGE_SEVERE_WARNING", "HIGH (Significant Coastal Inundation)", "RELOCATE_LOWLAND_HERDS_AND_SHELTER_ANIMALS", "HIGH (Heavy Waterlogging & Lodging)"
    else:
        warn_lvl, flood_lvl, animal_status, ag_lvl = "YELLOW_WATCH", "MODERATE (Localized Coastal Flooding)", "PREPARE_FEED_RESERVES_AND_SECURE_BARNS", "MODERATE (Localized Crop Damage)"

    return {
        "warning_level": warn_lvl, "exposure_regime": "COASTAL_IMPACT_ZONE",
        "affected_region": ", ".join([m[0] for m in matched]), "ocean_sst_C": sst_core_C, "estimated_rain_24h_mm": est_rain_24h_mm,
        "human_impact": {"exposed_population": exposed_pop, "conformal_cone_area_km2": round(cone_area_km2, 0)},
        "animal_protection": {"exposed_livestock_head": exposed_livestock, "evacuation_status": animal_status},
        "agriculture": {"exposed_cropland_km2": exposed_cropland_km2, "risk_level": ag_lvl, "primary_crops": ", ".join(sorted(set(c.strip() for m in matched for c in m[11].split(","))))},
        "flood_and_infrastructure": {"flood_risk": flood_lvl, "hospitals_in_cone": hospitals_at_risk},
    }
