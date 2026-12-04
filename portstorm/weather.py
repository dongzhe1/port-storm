"""Storm weather penalty on main-engine fuel in open water, after Kwon (2008), with ERA5 10 m wind.

`download` fetches ERA5 hourly 10 m wind (u, v) from the Copernicus Climate Data Store for the days the penalty needs:
every event of storm_exposure.csv (eye within 200 km, at least 34 kt) from 2 days before to 2 days after its exposure
period, on the same calendar days of every year 2015-2023 (the baseline years use the same days); area 17-46 N,
100-60 W at 0.25 deg; one file per month, era5_wind_YYYY_MM.nc. Months already present are skipped. Needs
`pip install "cdsapi>=0.7.2" xarray netCDF4`, a CDS key in ~/.cdsapirc (or the file in CDSAPI_RC) and the ERA5 licence
accepted on the dataset page "ERA5 hourly data on single levels from 1940 to present".

`penalty` takes every open-water message (tier map) of a moving ship (main engine on, >= 3 kn) at the event complexes
on these days:
  wind        ERA5 u, v at the nearest 0.25 deg cell and hour; Beaufort number BN; direction the wind comes from
              relative to the course (course from the ship's consecutive positions; beam where there is none)
  speed loss  dV/V = C_beta x C_U x C_Form / 100, clipped to 0-0.9:
              C_beta  head (0-30 deg) 1; bow (30-60) (1.7 - 0.03 (BN-4)^2)/2; beam (60-150) (0.9 - 0.06 (BN-6)^2)/2;
                      following (150-180) (0.4 - 0.03 (BN-8)^2)/2
              C_U     by block coefficient Cb (standard value of the GHG4 class, CB below) and Froude number
                      Fn = V / sqrt(g L) (observed speed, registry length); ballast curves (Cb >= 0.75) when the AIS
                      draught is below 75% of the registry draught
              C_Form  0.5 BN + BN^6.5 / (2.7 Vol^(2/3)) loaded, 0.7 BN + ... in ballast, container ships
                      0.7 BN + BN^6.5 / (22 Vol^(2/3)); Vol = registry displacement / 1.025, else Cb L B T
  power       P_storm = P / (1 - dV/V)^3 on top of the fuel model's power (which has eta_w and eta_f), at most 98% of
              installed power; main-engine fuel x P_storm / P x SFC(load_storm) / SFC(load) (not for steam turbines);
              LNG pilot fuel scales with power
Writes weather_penalty.csv (date x complex x class x GHG4 class: messages; ship-hours in open water, with the penalty
applied, at BN >= 8, capped at 98%, without a wind cell, without registry size, with the course fallback; main-engine
fuel and CO2 without and with the penalty) and weather_penalty_cb.csv (the block coefficients).

    python -m portstorm weather download --exposure storm_exposure.csv --out era5/
    python -m portstorm weather penalty --src fuel/ --tier-map tier_map.parquet --exposure storm_exposure.csv \\
        --sp sp_global_export.csv --era5 era5/ --out out/tiers
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .engine_load import event_complexes
from .parallel import imap
from .zones import GHG4_CLASS, TRANSIT_SOG, classify_by_map

CDS_URL = "https://cds.climate.copernicus.eu/api"
AREA = [46, -100, 17, -60]                       # N, W, S, E
YEARS = range(2015, 2024)
PAD_DAYS = 2
COLS = ["imo", "base_date_time", "latitude", "longitude", "sog", "draft", "ghg4_class", "engine", "interval_h",
        "me_load", "me_kw", "me_ref_kw", "me_fuel_t", "pilot_fuel_t", "ae_fuel_t", "boiler_fuel_t", "co2_t"]
CB = {"Oil tanker": 0.85, "Chemical tanker": 0.80, "Other liquids tankers": 0.80, "Liquefied gas tanker": 0.75,
      "Bulk carrier": 0.80, "General cargo": 0.70, "Refrigerated bulk": 0.60, "Container": 0.60, "Vehicle": 0.60,
      "Ro-Ro": 0.60, "Ferry-RoPax": 0.60, "Ferry-pax only": 0.55, "Cruise": 0.65, "Yacht": 0.55, "Service - tug": 0.55,
      "Offshore": 0.70, "Service - other": 0.65, "Miscellaneous - fishing": 0.60, "Miscellaneous - other": 0.70}
CB_DEFAULT = 0.70
CU = {(0.55, 0): (1.7, -1.4, -7.4), (0.60, 0): (2.2, -2.5, -9.7), (0.65, 0): (2.6, -3.7, -11.6),
      (0.70, 0): (3.1, -5.3, -12.4), (0.75, 0): (2.4, -10.6, -9.5), (0.80, 0): (2.6, -13.1, -15.1),
      (0.85, 0): (3.1, -18.7, 28.0), (0.75, 1): (2.6, -12.5, -13.5), (0.80, 1): (3.0, -16.3, -21.6),
      (0.85, 1): (3.4, -20.9, 31.8)}
BN_EDGES = [0.5, 1.6, 3.4, 5.5, 8.0, 10.8, 13.9, 17.2, 20.8, 24.5, 28.5, 32.7]
BALLAST_RATIO, MAX_LOSS, LOAD_CAP, CF_PILOT, G = 0.75, 0.9, 0.98, 3.206, 9.81
_SP: dict = {}
_ERA: dict = {}


# ------------------------------------------------------------------ days and download
def storm_days(exposure: str | Path, years=YEARS) -> pd.DatetimeIndex:
    """every day from 2 days before to 2 days after the exposure period of each event, in every year"""
    ex = pd.read_csv(exposure, parse_dates=["exposure_start", "exposure_end"])
    ev = ex[(ex.min_dist_km <= 200) & (ex.wind_max_in_window_kt >= 34)]
    md = set()
    for s, e in zip(ev.exposure_start.dt.normalize(), ev.exposure_end.dt.normalize()):
        for d in pd.date_range(s - pd.Timedelta(days=PAD_DAYS), e + pd.Timedelta(days=PAD_DAYS)):
            md.add((d.month, d.day))
    days = []
    for y in years:
        for m, d in md:
            try:
                days.append(pd.Timestamp(year=y, month=m, day=d))
            except ValueError:                   # 29 February
                pass
    return pd.DatetimeIndex(sorted(days))


def read_key(path: Path) -> str:
    for line in path.read_text().splitlines():
        if line.strip().startswith("key:"):
            return line.split(":", 1)[1].strip()
    raise SystemExit(f"no 'key:' line in {path}")


def download(a) -> int:
    days = storm_days(a.exposure, range(a.first_year, a.last_year + 1))
    months = days.to_series().groupby([days.year, days.month]).apply(lambda s: sorted({d.day for d in s}))
    a.out.mkdir(parents=True, exist_ok=True)
    todo = [(y, m, dd) for (y, m), dd in months.items()
            if not ((a.out / f"era5_wind_{y}_{m:02d}.nc").exists() and (a.out / f"era5_wind_{y}_{m:02d}.nc").stat().st_size)]
    print(f"{len(days)} days in {len(months)} months, {len(todo)} months to fetch, area {AREA}", flush=True)
    if a.dry_run or not todo:
        return 0
    try:
        import cdsapi
    except ImportError:
        raise SystemExit('cdsapi missing: pip install "cdsapi>=0.7.2" xarray netCDF4')
    rc = Path(os.environ.get("CDSAPI_RC", Path.home() / ".cdsapirc"))
    c = cdsapi.Client(url=CDS_URL, key=read_key(rc), quiet=True)
    failed = 0
    for y, m, dd in todo:
        target = a.out / f"era5_wind_{y}_{m:02d}.nc"
        req = {"product_type": ["reanalysis"], "variable": ["10m_u_component_of_wind", "10m_v_component_of_wind"],
               "year": [str(y)], "month": [f"{m:02d}"], "day": [f"{d:02d}" for d in dd],
               "time": [f"{h:02d}:00" for h in range(24)], "data_format": "netcdf", "download_format": "unarchived",
               "area": AREA}
        for attempt in range(3):
            try:
                tmp = target.with_suffix(".part")
                c.retrieve("reanalysis-era5-single-levels", req, str(tmp))
                tmp.rename(target)
                print(f"got {target.name} ({len(dd)} days)", flush=True)
                break
            except Exception as e:                # licence, queue or network; the message names which
                msg = str(e).splitlines()[0][:300]
                print(f"{target.name}: attempt {attempt + 1} failed: {msg}", flush=True)
                if "licen" in msg.lower() or "401" in msg or "403" in msg:
                    print("  -> accept the ERA5 licence on the CDS dataset page, or check the key", flush=True)
                    return 1
                time.sleep(60)
        else:
            failed += 1
    print(f"done, {failed} months failed", flush=True)
    return 1 if failed else 0


# ------------------------------------------------------------------ penalty
def sfc(L):
    return 0.455 * L ** 2 - 0.710 * L + 1.280            # ghg4_tables load correction, Eq. (10)


def registry(path: str) -> pd.DataFrame:
    if path not in _SP:
        want = ["IMO_Number", "Length", "Length_Overall_LOA", "Breadth", "Draught", "Displacement"]
        s = pd.read_csv(path, usecols=lambda c: c in want, encoding="latin-1", low_memory=False)
        s = s.reindex(columns=want).apply(pd.to_numeric, errors="coerce").dropna(subset=["IMO_Number"])
        s = s.drop_duplicates("IMO_Number")
        s["L"] = s.Length.where(s.Length > 0, 0.96 * s.Length_Overall_LOA)
        _SP[path] = s.rename(columns={"IMO_Number": "imo"}).set_index("imo")[["L", "Breadth", "Draught", "Displacement"]]
    return _SP[path]


def era5(path: str):
    if path not in _ERA:
        import xarray as xr
        _ERA.clear()
        with xr.open_dataset(path) as ds:
            tn = "valid_time" if "valid_time" in ds.coords else "time"
            u, v = ds["u10"], ds["v10"]
            if "expver" in u.dims:
                u, v = u.max("expver"), v.max("expver")
            u, v = u.transpose(tn, "latitude", "longitude"), v.transpose(tn, "latitude", "longitude")
            hours = ds[tn].values.astype("datetime64[h]").astype(np.int64)
            _ERA[path] = (hours, ds.latitude.values, ds.longitude.values, u.values.astype(np.float32), v.values.astype(np.float32))
    return _ERA[path]


def bearing(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = (np.radians(x) for x in (la1, lo1, la2, lo2))
    y = np.sin(lo2 - lo1) * np.cos(la2)
    x = np.cos(la1) * np.sin(la2) - np.sin(la1) * np.cos(la2) * np.cos(lo2 - lo1)
    return np.degrees(np.arctan2(y, x)) % 360


def course(df: pd.DataFrame) -> np.ndarray:
    """course over ground from the next position of the same ship (within 2 h), else from the previous one"""
    g = df.groupby("imo", sort=False)
    t = df.t.to_numpy().astype("datetime64[s]").astype(np.int64)
    out = np.full(len(df), np.nan)
    for k in (-1, 1):
        lat2, lon2 = g.latitude.shift(k).to_numpy(), g.longitude.shift(k).to_numpy()
        t2 = g.t.shift(k).to_numpy().astype("datetime64[s]").astype(np.int64)
        ok = ~np.isnan(lat2) & (np.abs(t2 - t) <= 7200) & ((np.abs(lat2 - df.latitude.to_numpy()) + np.abs(lon2 - df.longitude.to_numpy())) > 1e-3)
        b = bearing(df.latitude.to_numpy(), df.longitude.to_numpy(), lat2, lon2) if k == -1 else \
            bearing(lat2, lon2, df.latitude.to_numpy(), df.longitude.to_numpy())
        out = np.where(np.isnan(out) & ok, b, out)
    return out


def speed_loss(bn, rel, cb, fn, ballast, container, vol):
    c_beta = np.select([rel <= 30, rel <= 60, rel <= 150],
                       [1.0, (1.7 - 0.03 * (bn - 4) ** 2) / 2, (0.9 - 0.06 * (bn - 6) ** 2) / 2],
                       (0.4 - 0.03 * (bn - 8) ** 2) / 2)
    cu = np.full(len(bn), np.nan)
    for (c, b), (a0, a1, a2) in CU.items():
        sel = (cb == c) & ((ballast & (cb >= 0.75)) == bool(b))
        cu = np.where(sel, a0 + a1 * fn + a2 * fn ** 2, cu)
    v23 = vol ** (2.0 / 3.0)
    form = np.where(container, 0.7 * bn + bn ** 6.5 / (22 * v23),
                    np.where(ballast, 0.7, 0.5) * bn + bn ** 6.5 / (2.7 * v23))
    return np.clip(c_beta * cu * form / 100.0, 0.0, MAX_LOSS)


def one_day(task):
    path, map_path, complexes, sp_path, era_path = task
    df = pd.read_parquet(path, columns=COLS)
    df = df[df.interval_h.notna()]
    df = classify_by_map(df.reset_index(drop=True), map_path)
    df = df[df.complex.isin(complexes) & (df.tier == "offshore")].copy()
    if df.empty:
        return None
    df["t"] = pd.to_datetime(df.base_date_time)
    df = df.sort_values(["imo", "t"]).reset_index(drop=True)
    df["vclass"] = df.ghg4_class.map(GHG4_CLASS).fillna("other")
    cog = course(df)
    hours, lat, lon, U, V = era5(era_path)
    mh = (df.t + pd.Timedelta(minutes=30)).dt.floor("h").to_numpy().astype("datetime64[h]").astype(np.int64)
    it = np.searchsorted(hours, mh).clip(0, len(hours) - 1)
    mlon = df.longitude.to_numpy() % 360 if lon.max() > 180 else df.longitude.to_numpy()
    ia = np.rint((df.latitude.to_numpy() - lat[0]) / (lat[1] - lat[0])).astype(int)
    io = np.rint((mlon - lon[0]) / (lon[1] - lon[0])).astype(int)
    has_wind = (hours[it] == mh) & (ia >= 0) & (ia < len(lat)) & (io >= 0) & (io < len(lon))
    ia, io = ia.clip(0, len(lat) - 1), io.clip(0, len(lon) - 1)
    u, v = U[it, ia, io].astype(float), V[it, ia, io].astype(float)
    ws = np.hypot(u, v)
    bn = np.searchsorted(BN_EDGES, ws, side="right").astype(float)
    wfrom = np.degrees(np.arctan2(-u, -v)) % 360
    rel = np.abs((wfrom - np.nan_to_num(cog, nan=0.0) + 180) % 360 - 180)
    rel = np.where(np.isnan(cog), 90.0, rel)
    reg = registry(sp_path).reindex(df.imo.to_numpy())
    cb = df.ghg4_class.map(CB).fillna(CB_DEFAULT).to_numpy()
    L, B, T, disp = (reg[c].to_numpy() for c in ("L", "Breadth", "Draught", "Displacement"))
    vol = np.where(disp > 0, disp / 1.025, cb * L * B * T)
    has_dims = (L > 0) & (vol > 0)
    with np.errstate(all="ignore"):
        fn = df.sog.to_numpy() * 0.5144 / np.sqrt(G * np.where(L > 0, L, np.nan))
        ballast = (df.draft.to_numpy() / T) < BALLAST_RATIO
    moving = (df.me_kw.to_numpy() > 0) & (df.sog.to_numpy() >= TRANSIT_SOG)
    apply = moving & has_wind & has_dims
    with np.errstate(all="ignore"):
        f = np.where(apply, speed_loss(bn, rel, cb, np.nan_to_num(fn), ballast, (df.ghg4_class == "Container").to_numpy(),
                                       np.where(vol > 0, vol, 1.0)), 0.0)
    f = np.nan_to_num(f)
    p, pref, load = df.me_kw.to_numpy(), df.me_ref_kw.to_numpy(), df.me_load.to_numpy()
    with np.errstate(all="ignore"):
        ps = np.where(apply, np.maximum(p, np.minimum(p / (1 - f) ** 3, LOAD_CAP * pref)), p)
        ratio = np.where(p > 0, ps / p, 1.0)
        ls = np.where(pref > 0, ps / pref, load)
        sfc_r = np.where((df.engine.to_numpy() != "ST") & (load > 0), sfc(ls) / sfc(load), 1.0)
    me_s = df.me_fuel_t.to_numpy() * ratio * sfc_r
    pilot_add = df.pilot_fuel_t.to_numpy() * (ratio - 1)
    base_fuel = (df.me_fuel_t + df.ae_fuel_t + df.boiler_fuel_t).to_numpy()
    with np.errstate(all="ignore"):
        cf = np.where(base_fuel > 0, (df.co2_t.to_numpy() - df.pilot_fuel_t.to_numpy() * CF_PILOT) / base_fuel, 3.114)
    h = df.interval_h.to_numpy()
    df = df.assign(date=df.t.dt.date, h_applied=np.where(apply, h, 0.0), h_bn8=np.where(apply & (bn >= 8), h, 0.0),
                   h_capped=np.where(apply & (ps >= LOAD_CAP * pref - 1e-6) & (ps > p), h, 0.0),
                   h_no_wind=np.where(moving & ~has_wind, h, 0.0), h_no_dims=np.where(moving & has_wind & ~has_dims, h, 0.0),
                   h_cog_fb=np.where(apply & np.isnan(cog), h, 0.0), me_fuel_storm_t=me_s,
                   co2_storm_t=df.co2_t.to_numpy() + (me_s - df.me_fuel_t.to_numpy()) * cf + pilot_add * CF_PILOT)
    return (df.groupby(["date", "complex", "vclass", "ghg4_class"], as_index=False)
              .agg(n_messages=("sog", "size"), hours=("interval_h", "sum"), hours_penalty_applied=("h_applied", "sum"),
                   hours_bn8_plus=("h_bn8", "sum"), hours_capped=("h_capped", "sum"), hours_no_wind=("h_no_wind", "sum"),
                   hours_no_registry_size=("h_no_dims", "sum"), hours_course_fallback=("h_cog_fb", "sum"),
                   me_fuel_t=("me_fuel_t", "sum"), me_fuel_storm_t=("me_fuel_storm_t", "sum"),
                   co2_t=("co2_t", "sum"), co2_storm_t=("co2_storm_t", "sum")))


def penalty(a) -> int:
    complexes = event_complexes(a.exposure)
    tasks, no_fuel, no_era = [], 0, 0
    for d in storm_days(a.exposure):
        f = a.src / f"ghg4_fuel_msg_{d:%Y-%m-%d}.parquet"
        e = a.era5 / f"era5_wind_{d:%Y_%m}.nc"
        if not f.exists():
            no_fuel += 1                          # outside the AIS period
            continue
        if not e.exists():
            no_era += 1
            continue
        tasks.append((str(f), str(a.tier_map), complexes, str(a.sp), str(e)))
    print(f"{len(tasks)} storm days with fuel and ERA5, {no_fuel} without fuel files, {no_era} without ERA5", flush=True)
    if not tasks or no_era:
        print("ERA5 missing for some days with fuel files: run `weather download` first")
        return 1
    tasks.sort(key=lambda x: x[4])                # one ERA5 month per worker at a time
    out = [r for r in imap(one_day, tasks, a.workers) if r is not None]
    if not out:
        print("no open-water messages at the event complexes on these days")
        return 1
    a.out.mkdir(parents=True, exist_ok=True)
    d = pd.concat(out, ignore_index=True).sort_values(["date", "complex", "vclass", "ghg4_class"])
    d.to_csv(a.out / "weather_penalty.csv", index=False, float_format="%.6g")
    pd.Series(CB, name="block_coefficient").rename_axis("ghg4_class").to_csv(a.out / "weather_penalty_cb.csv")
    s = d[["hours", "hours_penalty_applied", "hours_bn8_plus", "hours_capped", "me_fuel_t", "me_fuel_storm_t",
           "co2_t", "co2_storm_t"]].sum()
    print(f"{len(d):,} rows -> {a.out / 'weather_penalty.csv'}")
    print(s.round(0).to_string())
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download", help="ERA5 10 m wind for the storm days")
    d.add_argument("--exposure", type=Path, required=True)
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--first-year", type=int, default=YEARS[0])
    d.add_argument("--last-year", type=int, default=YEARS[-1])
    d.add_argument("--dry-run", action="store_true")
    q = sub.add_parser("penalty", help="main-engine fuel and CO2 with and without the weather penalty")
    q.add_argument("--src", type=Path, required=True, help="directory of fuel parquets")
    q.add_argument("--tier-map", type=Path, required=True)
    q.add_argument("--exposure", type=Path, required=True)
    q.add_argument("--sp", type=Path, required=True, help="S&P vessel export (length, breadth, draught, displacement)")
    q.add_argument("--era5", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    return download(a) if a.cmd == "download" else penalty(a)


if __name__ == "__main__":
    sys.exit(main())
