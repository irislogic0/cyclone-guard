import os, urllib.request
import pandas as pd

IBTRACS_URL = "https://" + "www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r01/access/csv/ibtracs.last3years.list.v04r01.csv"
CACHE_PATH = "global_data/ibtracs_last3years.csv"

def load_global_ibtracs(force_refresh=False):
    if force_refresh or not os.path.exists(CACHE_PATH) or os.path.getsize(CACHE_PATH) < 10000:
        urllib.request.urlretrieve(IBTRACS_URL, CACHE_PATH)
    cols = ["SID", "SEASON", "BASIN", "NAME", "ISO_TIME", "LAT", "LON", "WMO_WIND", "USA_WIND"]
    df = pd.read_csv(CACHE_PATH, usecols=cols, skiprows=[1], low_memory=False)
    df["LAT"] = pd.to_numeric(df["LAT"], errors="coerce")
    df["LON"] = pd.to_numeric(df["LON"], errors="coerce")
    df["WIND_KT"] = pd.to_numeric(df["USA_WIND"], errors="coerce").fillna(pd.to_numeric(df["WMO_WIND"], errors="coerce")).fillna(35.0)
    df = df.dropna(subset=["LAT", "LON"]).copy()
    df["BASIN"] = df["BASIN"].fillna("NA").replace({"NA": "AL", "NI": "IO"})
    return df
