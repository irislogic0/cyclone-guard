# DATA CARD — CYCLONE GUARD v4.0

## 1. Primary Meteorological Data Sources
* **NOAA / NHC ATCF Archive (`2016–2026`):** Best Track (`b-deck`) verified 6-hourly positions (`00, 06, 12, 18 UTC`) and operational dynamical guidance (`a-deck`: `AVNO/GFS`, `HWRF`, `UKM2`, `CMC`, `OFCL`, `HCCA`, `CLP5`) across North Atlantic (`AL`) and Eastern Pacific (`EP`) basins (425 total storms).
* **NOAA GOES-16 ABI L2 CMIPF (`2022–2025`):** Band 13 (`10.3 µm` clean infrared) cloud-top brightness temperatures accessed via public AWS S3 (`noaa-goes16`).

## 2. Temporal Leakage Prevention
* Strict out-of-time partitioning: `Train (2016–2021)`, `Split Conformal Calibration (2022–2023)`, `Out-of-Time Test (2024–2026)`.
* Satellite scans are strictly queried prior to synoptic initialization (`dt_utc - 20 min`).
