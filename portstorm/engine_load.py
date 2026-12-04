"""Main-engine load and sea-mode generator and boiler fuel by tier, per day (inputs of the arrival-management model).

Tankers and cargo ships at the port complexes with a cyclone event (eye within 200 km, at least 34 kt, in
storm_exposure.csv); every message is placed with the tier map as `zones --tier-map` does. Per day x complex x tier x
class:
  hours, on_hours                    ship-hours, and ship-hours with the main engine on
  load_x_hours                       main-engine load x hours while on (mean load = load_x_hours / on_hours)
  ae_fuel_t, boiler_fuel_t           generator and boiler fuel as modelled
  ae_fuel_sea_t, boiler_fuel_sea_t   the same hours at GHG4 Table 17 sea-mode power (small-engine tree as in `fuel`)
Writes me_load_by_zone.csv.

    python -m portstorm load --src fuel/ --tier-map tier_map.parquet --exposure storm_exposure.csv --out out/tiers
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import ghg4_tables as T
from .parallel import imap
from .zones import FUEL_FILES, GHG4_CLASS, classify_by_map

COLS = ["imo", "base_date_time", "latitude", "longitude", "sog", "ghg4_class", "size_bin", "interval_h",
        "me_load", "me_kw", "me_ref_kw", "ae_kw", "boiler_kw", "ae_fuel_t", "boiler_fuel_t"]
OUT_COLS = ["hours", "on_hours", "load_x_hours", "ae_fuel_t", "boiler_fuel_t", "ae_fuel_sea_t", "boiler_fuel_sea_t"]


def event_complexes(exposure: str | Path) -> list[str]:
    ex = pd.read_csv(exposure)
    return sorted(ex[(ex.min_dist_km <= 200) & (ex.wind_max_in_window_kt >= 34)].port.unique())


def sea_power(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """GHG4 Table 17 sea-mode auxiliary and boiler power (kW) of each message's ship, with the small-engine tree."""
    ae, bo = np.zeros(len(df)), np.zeros(len(df))
    for (cls, k), ix in df.groupby(["ghg4_class", "size_bin"]).groups.items():
        row = T.TABLE17.get(cls)
        if row is None:
            continue
        r = row[min(int(k) - 1, len(row) - 1)]
        i = df.index.get_indexer(ix)
        bo[i], ae[i] = float(r[3]), float(r[7])
    pref = df.me_ref_kw.to_numpy()
    small, mid = pref < T.AE_TREE_OFF_KW, (pref >= T.AE_TREE_OFF_KW) & (pref <= T.AE_TREE_SMALL_KW)
    ae = np.where(small, 0.0, np.where(mid, T.AE_TREE_SMALL_FRAC * pref, ae))
    bo = np.where(small, 0.0, bo)
    return ae, bo


def one_day(task) -> pd.DataFrame:
    path, map_path, complexes = task
    df = pd.read_parquet(path, columns=COLS)
    df = df[df.interval_h.notna() & df.ghg4_class.map(GHG4_CLASS).isin(["tanker", "cargo"])]
    if df.empty:
        return pd.DataFrame()
    df = classify_by_map(df.reset_index(drop=True), map_path)
    df = df[(df.tier != "outside") & df.complex.isin(complexes)].reset_index(drop=True)
    if df.empty:
        return pd.DataFrame()
    df["date"] = pd.to_datetime(df.base_date_time).dt.date
    df["vclass"] = df.ghg4_class.map(GHG4_CLASS)
    ae_sea, bo_sea = sea_power(df)
    with np.errstate(all="ignore"):
        df["ae_fuel_sea_t"] = np.where(df.ae_kw > 0, df.ae_fuel_t * ae_sea / df.ae_kw, 0.0)
        df["boiler_fuel_sea_t"] = np.where(df.boiler_kw > 0, df.boiler_fuel_t * bo_sea / df.boiler_kw, 0.0)
    df["on_h"] = np.where(df.me_kw.to_numpy() > 0, df.interval_h, 0.0)
    df["load_h"] = df.me_load * df.on_h
    return (df.groupby(["date", "complex", "tier", "vclass"], as_index=False)
              .agg(hours=("interval_h", "sum"), on_hours=("on_h", "sum"), load_x_hours=("load_h", "sum"),
                   ae_fuel_t=("ae_fuel_t", "sum"), boiler_fuel_t=("boiler_fuel_t", "sum"),
                   ae_fuel_sea_t=("ae_fuel_sea_t", "sum"), boiler_fuel_sea_t=("boiler_fuel_sea_t", "sum")))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", type=Path, required=True, help="directory of fuel parquets")
    p.add_argument("--tier-map", type=Path, required=True)
    p.add_argument("--exposure", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    files = sorted(a.src.glob(FUEL_FILES))
    if not files:
        p.error(f"no {FUEL_FILES} in {a.src}")
    complexes = event_complexes(a.exposure)
    frames = [d for d in imap(one_day, [(str(f), str(a.tier_map), complexes) for f in files], a.workers) if len(d)]
    if not frames:
        print("no tanker or cargo messages at the event complexes")
        return 1
    a.out.mkdir(parents=True, exist_ok=True)
    d = pd.concat(frames, ignore_index=True).sort_values(["date", "complex", "tier", "vclass"])
    d.to_csv(a.out / "me_load_by_zone.csv", index=False, float_format="%.6g")
    print(f"{len(d):,} rows, {d.complex.nunique()} complexes -> {a.out / 'me_load_by_zone.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
