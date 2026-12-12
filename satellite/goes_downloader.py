import os, gzip
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import s3fs
import xarray as xr

# Otwarte archiwum NOAA GOES-16 (brak wymaganego konta/klucza API)
FS = s3fs.S3FileSystem(anon=True)
BUCKET = "noaa-goes16"
PRODUCT = "ABI-L2-CMIPF"   # Cloud & Moisture Imagery Full Disk (Kanal 13 = 10.3 um IR)

def parse_latlon(t):
    t = t.strip()
    if len(t) < 2 or t[-1] not in ("N", "S", "E", "W"):
        return np.nan
    v = float(t[:-1]) / 10.0
    return np.nan if v == 0.0 else (-v if t[-1] in ("S", "W") else v)

def load_storm_track(bdeck_path):
    rows = []
    opener = gzip.open if bdeck_path.endswith(".gz") else open
    with opener(bdeck_path, "rt", errors="ignore") as f:
        for line in f:
            p = [x.strip() for x in line.split(",")]
            if len(p) >= 9 and p[5].lstrip("-").isdigit() and int(p[5]) == 0:
                dt = datetime.strptime(p[2], "%Y%m%d%H")
                lat, lon = parse_latlon(p[6]), parse_latlon(p[7])
                if dt.hour in (0, 6, 12, 18) and not np.isnan(lat) and not np.isnan(lon):
                    vmax = float(p[8]) if p[8].isdigit() else np.nan
                    rows.append({"dt": dt, "lat": lat, "lon": lon, "vmax_kt": vmax})
    return pd.DataFrame(rows).drop_duplicates("dt").sort_values("dt")

def extract_goes_ir_features(dt_utc, storm_lat, storm_lon):
    """
    Pobiera skan GOES-16 Kanal 13 (10.3 um) z zachowaniem reżimu przyczynowego
    (wyłącznie skany sprzed chwili prognozy dt_utc) i wylicza cechy fizyczne rdzenia:
    - min_bt_K: minimalna temperatura wierzchołków chmur (głębokość konwekcji)
    - cold_cloud_frac_210K: ułamek obszaru < 210 K (głęboka konwekcja)
    - core_symmetry_std: odchylenie std temperatury w promieniu 2° (symetria oka/CDO)
    """
    # Szukamy skanu z godziny poprzedzajacej dt_utc (zero przecieku przyszlosci!)
    obs_dt = dt_utc - timedelta(minutes=20)
    year = obs_dt.year
    doy = obs_dt.timetuple().tm_yday
    hour = obs_dt.hour
    prefix = f"{BUCKET}/{PRODUCT}/{year}/{doy:03d}/{hour:02d}/"

    try:
        files = [f for f in FS.ls(prefix) if "M6C13_" in f or "M3C13_" in f]
        if not files:
            return None
        s3_path = files[0]
        with FS.open(s3_path, "rb") as fobj:
            ds = xr.open_dataset(fobj, engine="h5netcdf")
            # Przyblizona projekcja geostacjonarna GOES-16 (sub-satellite lon = -75.2)
            sat_h = float(ds["goes_imager_projection"].perspective_point_height)
            lon_0 = np.radians(float(ds["goes_imager_projection"].longitude_of_projection_origin))
            r_eq = float(ds["goes_imager_projection"].semi_major_axis)
            r_pol = float(ds["goes_imager_projection"].semi_minor_axis)

            # Wycinamy podokno co 4 piksel dla szybkosci (~8 km rozdzielczosci)
            x = ds["x"].values[::4]
            y = ds["y"].values[::4]
            cmi = ds["CMI"].values[::4, ::4]

            X, Y = np.meshgrid(x, y)
            a = np.sin(X)**2 + (np.cos(X)**2) * (np.cos(Y)**2 + (r_eq**2 / r_pol**2) * np.sin(Y)**2)
            b = -2.0 * (sat_h + r_eq) * np.cos(X) * np.cos(Y)
            c = (sat_h + r_eq)**2 - r_eq**2
            disc = b**2 - 4 * a * c
            valid = disc > 0
            rs = np.where(valid, (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a), np.nan)
            sx = rs * np.cos(X) * np.cos(Y)
            sy = -rs * np.sin(X)
            sz = rs * np.cos(X) * np.sin(Y)

            lat_grid = np.degrees(np.arctan((r_eq**2 / r_pol**2) * sz / np.sqrt(((sat_h + r_eq) - sx)**2 + sy**2)))
            lon_grid = np.degrees(lon_0 - np.arctan2(sy, (sat_h + r_eq) - sx))

            dist_deg = np.sqrt((lat_grid - storm_lat)**2 + (lon_grid - storm_lon)**2)
            core_mask = (dist_deg <= 2.5) & np.isfinite(cmi)
            if core_mask.sum() < 20:
                return None

            core_bt = cmi[core_mask]
            return {
                "goes_file": s3_path.split("/")[-1],
                "min_bt_K": round(float(np.min(core_bt)), 2),
                "mean_bt_K": round(float(np.mean(core_bt)), 2),
                "cold_frac_210K": round(float(np.mean(core_bt < 210.0)), 4),
                "core_bt_std_K": round(float(np.std(core_bt)), 2),
            }
    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    # Test na przykladowym huraganie z archiwum (np. Hurricane Milton AL142024 lub Beryl AL022024)
    sample_bdeck = "data_atcf/bal142024.dat.gz" if os.path.exists("data_atcf/bal142024.dat.gz") else sorted([f"data_atcf/{f}" for f in os.listdir("data_atcf") if f.startswith("bal") and f.endswith("2024.dat.gz")])[-1]
    print(f"Testowanie synchronizacji GOES-16 dla: {sample_bdeck}")
    df_tr = load_storm_track(sample_bdeck)
    sample_rows = []
    for _, r in df_tr.iloc[2:7].iterrows():
        feats = extract_goes_ir_features(r["dt"], r["lat"], r["lon"])
        if feats and "error" not in feats:
            sample_rows.append({"dt_utc": r["dt"], "lat": r["lat"], "lon": r["lon"], "vmax_kt": r["vmax_kt"], **feats})
    df_sat = pd.DataFrame(sample_rows)
    df_sat.to_csv("satellite/sample_goes_sync.csv", index=False)
    print(df_sat.to_string(index=False))
