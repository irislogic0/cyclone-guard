from datetime import timedelta
import numpy as np
import s3fs
import xarray as xr

FS = s3fs.S3FileSystem(anon=True)
SST_BUCKET = "noaa-cdr-sea-surface-temp-optimum-interpolation-pds"

def extract_ocean_sst_features(dt_utc, storm_lat, storm_lon):
    obs_date = (dt_utc - timedelta(days=1)).strftime("%Y%m%d")
    ym = obs_date[:6]
    s3_path = f"{SST_BUCKET}/data/v2.1/avhrr/{ym}/oisst-avhrr-v02r01.{obs_date}.nc"
    lon_360 = storm_lon % 360.0
    try:
        if not FS.exists(s3_path):
            return None
        with FS.open(s3_path, "rb") as fobj:
            ds = xr.open_dataset(fobj, engine="h5netcdf")
            sub = ds["sst"].isel(time=0, zlev=0).sel(
                lat=slice(storm_lat - 2.0, storm_lat + 2.0),
                lon=slice(lon_360 - 2.0, lon_360 + 2.0)
            )
            vals = sub.values
            valid = vals[np.isfinite(vals)]
            if len(valid) == 0:
                return None
            sst_core = float(np.mean(valid))
            return {
                "sst_date": obs_date,
                "sst_core_C": round(sst_core, 2),
                "sst_max_C": round(float(np.max(valid)), 2),
                "thermal_fuel_26C": round(max(0.0, sst_core - 26.0), 2),
            }
    except Exception:
        return None
