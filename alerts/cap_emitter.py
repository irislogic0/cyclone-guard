import uuid
from datetime import datetime, timezone

def build_cap_v12_alert(storm_id, basin, cg_lat, cg_lon, cone_90_km, ri_prob, impact_report):
    sent_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    warn_lvl = impact_report.get("warning_level", "MARINE_ADVISORY")
    sev_map = {"RED_EMERGENCY_EVACUATION": ("Extreme", "Immediate", "Certain"), "ORANGE_SEVERE_WARNING": ("Severe", "Expected", "Likely")}
    severity, urgency, certainty = sev_map.get(warn_lvl, ("Moderate", "Future", "Possible"))
    return {
        "cap_version": "1.2",
        "identifier": f"CYCLONE-GUARD-{storm_id}-{uuid.uuid4().hex[:8].upper()}",
        "sender": "cyclone-guard-global@early-warning.org",
        "sent": sent_iso, "status": "Actual", "msgType": "Alert", "scope": "Public",
        "info": {
            "category": ["Met", "Geo", "Env", "Rescue"],
            "event": f"Tropical Cyclone Multi-Sector Hazard Warning ({basin})",
            "urgency": urgency, "severity": severity, "certainty": certainty,
            "headline": f"[{warn_lvl}] {impact_report.get('affected_region')} — 90% Conformal Cone {cone_90_km:.1f} km | RI Prob {ri_prob*100:.1f}%",
            "parameter": {
                "conformal_cone_90_km": round(cone_90_km, 1),
                "rapid_intensification_prob": round(ri_prob, 4),
                "exposed_population": impact_report["human_impact"]["exposed_population"],
                "exposed_livestock_head": impact_report["animal_protection"]["exposed_livestock_head"],
                "exposed_cropland_km2": impact_report["agriculture"]["exposed_cropland_km2"],
                "hospitals_in_cone": impact_report["flood_and_infrastructure"]["hospitals_in_cone"],
            }
        }
    }
