"""Tables of the revision analyses (analysis/frontiers_B*.py) from the fuel-stage messages and the raw AIS.

Every message is placed with the tier map as `zones --tier-map` does (finest cell first; a moving vessel in a berth
cell is in the channel) and also gets the distance of its cell to the nearest port polygon (d_km of the map). Only
port complexes with a cyclone event (eye within 200 km, at least 34 kt; storm_exposure.csv) are kept.

`tables` (fuel-stage messages):
  frontier_zone_bands.csv     date x complex x tier x cell grid (fine 0.005 / coarse 0.05 deg) x distance band x
                              class: messages, ship-hours, CO2 (B5 distance bands, B6 study-region size)
  frontier_reception.csv      date x complex x tier: messages, vessels, credited hours, unobserved hours (all, and
                              capped at 24 h per gap), gaps beyond the fill rules; each also for moving messages
                              (main engine on) (B1, ships in the fuel model)
  frontier_other_imo.csv      year x complex x tier x IMO for class "other": GHG4 class, hours, CO2 (B7a)

`raw-ais` (every vessel in the raw AIS, B1 and B7b):
  frontier_raw_ais.csv        date x complex x tier x group: messages, distinct MMSIs, ship-hours, unobserved hours
                              (capped at 24 h per gap), gaps beyond the fill rules
  A vessel (MMSI) is "model" when it is in that day's fuel-stage messages; otherwise it is typed from the S&P registry
  (IMO match, Shiptype_Level_5) or, without a match, from the AIS vessel type: tug, towboat, offshore supply, dredge,
  fishing, pleasure, cargo or tanker not in the model, other, unknown. Time per message follows the fuel stage: the
  interval to the vessel's next message, gaps up to 3 h observed, up to 72 h filled when both ends are stationary
  (<= 3 kn, < 1 nm apart), up to 6 h when moving, longer gaps unobserved. The last message of a day is credited up to
  midnight, at most 3 h (no look-ahead).

`vessels` (vessel-level tables, B2 and B8):
  frontier_waiting_spells.csv  B2. Waiting spells in the anchorage and offshore-holding cells of the --wait-ports
      (default: seven Lower Mississippi and Sabine-Neches complexes), tankers and cargo ships, over the ten days after
      the storm window of every hurricane event of these ports (eye within 200 km, >= 64 kt at closest approach), and
      over the same calendar days of every other year 2015-2023. A spell is a run of a vessel's consecutive messages
      in waiting cells of one complex. For each spell:
        next berth   the vessel's first berth stay (run of messages at < 1 kn in berth cells of the tier map, at
                     least 1 h) starting after the spell ends and within 14 days; its complex is the destination;
        port calls   (port_visits.csv, calls of at least 4 h) the call the vessel is in when the spell starts (the
                     anchorages often lie inside a port polygon), and the first call arriving after the spell starts,
                     within 14 days of its end.
  frontier_freeport_delta_vessels.csv  B8. Every vessel in the study region of --freeport (default Port Freeport)
      on --freeport-days (default 9-10 October 2020, Delta), by zone, with hours and CO2, and its previous and next
      port call.

    python -m portstorm revision tables --src fuel/ --tier-map tier_map.parquet --exposure storm_exposure.csv \\
        --out out/frontiers
    python -m portstorm revision raw-ais --ais ais/ --fuel fuel/ --sp sp_global_export.csv \\
        --tier-map tier_map.parquet --exposure storm_exposure.csv --out out/frontiers
    python -m portstorm revision vessels --src fuel/ --tier-map tier_map.parquet --exposure storm_exposure.csv \\
        --visits port_visits.csv --out out/frontiers
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .ais import find_day, list_days, read_polars
from .engine_load import event_complexes
from .parallel import imap
from .zones import FUEL_FILES, GHG4_CLASS, TRANSIT_SOG

BANDS = [-1, 25, 50, 100, 150, 200, 300, np.inf]
BAND_LABELS = ["0-25", "25-50", "50-100", "100-150", "150-200", "200-300", ">300"]
SPAN_CAP_HOURS = 24.0
TABLE_COLS = ["imo", "base_date_time", "latitude", "longitude", "sog", "ghg4_class", "interval_h", "unobserved_h",
              "me_kw", "co2_t"]
_MAP: dict = {}


def fuel_file(src: str | Path, date: str) -> Path:
    return Path(src) / FUEL_FILES.replace("*", date)


def omap(fn, tasks, workers: int) -> list:
    """fn over tasks in task order (the vessel tables depend on the order of ties)"""
    if workers <= 1:
        return [fn(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, tasks, chunksize=4))


def write(d: pd.DataFrame, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / name, index=False, float_format="%.6g")
    print(f"{name}: {len(d):,} rows", flush=True)


# ------------------------------------------------------------------ placing messages
def tier_map(path: str):
    if path not in _MAP:
        m = pd.read_parquet(path, columns=["gy", "gx", "res_deg", "complex", "tier", "d_km"])
        _MAP[path] = [(float(r), m[m.res_deg == r].drop_duplicates(["gy", "gx"]).drop(columns="res_deg"))
                      for r in sorted(m.res_deg.unique())]
    return _MAP[path]


def place(df: pd.DataFrame, path: str) -> pd.DataFrame:
    """complex, tier, d_km and grid of each message, finest grid first, as zones.classify_by_map; unplaced dropped"""
    out = pd.DataFrame({"complex": pd.Series([None] * len(df), dtype=object), "tier": None, "d_km": np.nan, "grid": None},
                       index=df.index)
    todo = np.ones(len(df), bool)
    for res, m in tier_map(path):
        k = pd.DataFrame({"gy": np.round(df.latitude.to_numpy() / res).astype(np.int32),
                          "gx": np.round(df.longitude.to_numpy() / res).astype(np.int32)})
        hit = k.merge(m, on=["gy", "gx"], how="left")
        sel = todo & hit.complex.notna().to_numpy()
        out.loc[sel, ["complex", "tier", "d_km"]] = hit.loc[sel, ["complex", "tier", "d_km"]].to_numpy()
        out.loc[sel, "grid"] = "fine" if res < 0.01 else "coarse"
        todo &= ~sel
    df = df.join(out)
    moving = df.sog.to_numpy() >= TRANSIT_SOG
    df.loc[moving & (df.tier == "port").to_numpy(), "tier"] = "channel"
    return df[df.tier.notna()]


# ------------------------------------------------------------------ tables
def tables_day(task):
    path, map_path, complexes = task
    df = pd.read_parquet(path, columns=TABLE_COLS)
    df = df[df.interval_h.notna()]
    df = place(df.reset_index(drop=True), map_path)
    df = df[df.complex.isin(complexes)].copy()
    if df.empty:
        return None
    df["date"] = pd.to_datetime(df.base_date_time).dt.date
    df["vclass"] = df.ghg4_class.map(GHG4_CLASS).fillna("other")
    df["band"] = pd.cut(df.d_km, BANDS, labels=BAND_LABELS).astype(str)
    df["moving"] = df.me_kw.to_numpy() > 0
    df["unobs_cap"] = df.unobserved_h.clip(upper=SPAN_CAP_HOURS)
    df["gap"] = (df.unobserved_h > 0).astype(int)
    bands = (df.groupby(["date", "complex", "tier", "grid", "band", "vclass"], as_index=False)
               .agg(n_messages=("sog", "size"), hours=("interval_h", "sum"), co2_t=("co2_t", "sum")))
    k = ["date", "complex", "tier"]
    rec = df.groupby(k).agg(n_messages=("sog", "size"), n_vessels=("imo", "nunique"), hours=("interval_h", "sum"),
                            unobserved_h=("unobserved_h", "sum"), unobserved_h_cap24=("unobs_cap", "sum"),
                            n_gaps=("gap", "sum"))
    mv = df[df.moving].groupby(k).agg(n_messages_moving=("sog", "size"), n_vessels_moving=("imo", "nunique"),
                                      hours_moving=("interval_h", "sum"), unobserved_h_moving=("unobserved_h", "sum"),
                                      unobserved_h_cap24_moving=("unobs_cap", "sum"), n_gaps_moving=("gap", "sum"))
    rec = rec.join(mv).fillna(0).reset_index()
    oth = df[df.vclass == "other"].assign(year=pd.to_datetime(df.base_date_time).dt.year)
    oth = (oth.groupby(["year", "complex", "tier", "imo", "ghg4_class"], as_index=False)
              .agg(hours=("interval_h", "sum"), co2_t=("co2_t", "sum")))
    return bands, rec, oth


def tables(a) -> int:
    files = sorted(a.src.glob(FUEL_FILES))
    if not files:
        print(f"no {FUEL_FILES} in {a.src}")
        return 1
    complexes = event_complexes(a.exposure)
    print(f"{len(files)} days, {len(complexes)} port complexes", flush=True)
    parts = [[], [], []]
    for r in imap(tables_day, [(str(f), str(a.tier_map), complexes) for f in files], a.workers):
        if r is not None:
            for lst, x in zip(parts, r):
                lst.append(x)
    if not parts[0]:
        print("no messages at the event complexes")
        return 1
    for name, lst in zip(["frontier_zone_bands", "frontier_reception", "frontier_other_imo"], parts):
        d = pd.concat(lst, ignore_index=True)
        if name == "frontier_other_imo":
            d = d.groupby(["year", "complex", "tier", "imo", "ghg4_class"], as_index=False)[["hours", "co2_t"]].sum()
        write(d.sort_values(list(d.columns[:3])), a.out, f"{name}.csv")
    return 0


# ------------------------------------------------------------------ raw AIS
NM_PER_RAD = 3440.065
AIS_TYPE = {52: "tug", 31: "towboat", 32: "towboat", 1023: "towboat", 33: "dredge", 30: "fishing", 1001: "fishing",
            1002: "fishing", 1010: "offshore supply", 36: "pleasure", 37: "pleasure", 1019: "pleasure"}
CARGO_TANKER = set(range(70, 90)) | {1003, 1004, 1016, 1017, 1021, 1022, 1024}
SP_TYPE = [("Tug", "tug"), ("Pusher", "towboat"), ("Towing", "towboat"), ("Offshore", "offshore supply"),
           ("Anchor Handling", "offshore supply"), ("Platform Supply", "offshore supply"), ("Crew", "offshore supply"),
           ("Standby", "offshore supply"), ("Dredg", "dredge"), ("Hopper", "dredge"), ("Fish", "fishing"),
           ("Trawler", "fishing"), ("Yacht", "pleasure")]
RAW_KEYS = ["date", "complex", "tier", "group"]
_SP: dict = {}


def sp_types(path: str) -> dict:
    if path not in _SP:
        s = pd.read_csv(path, usecols=["IMO_Number", "Shiptype_Level_5"], encoding="latin-1", low_memory=False)
        s["imo"] = pd.to_numeric(s.IMO_Number, errors="coerce")
        s = s.dropna(subset=["imo"]).drop_duplicates("imo")
        t = s.Shiptype_Level_5.astype(str)
        g = pd.Series("other", index=s.index)
        for key, lab in reversed(SP_TYPE):
            g[t.str.contains(key, case=False, regex=False)] = lab
        _SP[path] = dict(zip(s.imo.astype("int64"), g))
    return _SP[path]


def intervals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["MMSI", "BaseDateTime"]).reset_index(drop=True)
    g = df.groupby("MMSI", sort=False)
    t = df.BaseDateTime
    nxt = g.BaseDateTime.shift(-1)
    gap = (nxt - t).dt.total_seconds().to_numpy() / 3600.0
    last = np.isnan(gap)
    midnight = (t.dt.normalize() + pd.Timedelta(days=1) - t).dt.total_seconds().to_numpy() / 3600.0
    gap = np.where(last, np.minimum(midnight, 3.0), gap)
    lat, lon, sog = (df[c].to_numpy(float) for c in ("LAT", "LON", "SOG"))
    nlat, nlon, nsog = (g[c].shift(-1).to_numpy(float) for c in ("LAT", "LON", "SOG"))
    la1, lo1, la2, lo2 = (np.radians(x) for x in (lat, lon, np.nan_to_num(nlat, nan=lat), np.nan_to_num(nlon, nan=lon)))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    dist = 2 * np.arcsin(np.sqrt(np.clip(h, 0, 1))) * NM_PER_RAD
    stat = (sog <= 3.0) & (np.nan_to_num(nsog, nan=sog) <= 3.0) & (dist < 1.0)
    ok = (gap <= 3.0) | (stat & (gap <= 72.0)) | (~stat & (gap <= 6.0))
    df["hours"] = np.where(ok, gap, 0.0)
    df["unobs_h"] = np.where(ok, 0.0, np.minimum(gap, 24.0))
    df["gap"] = (~ok).astype(int)
    return df


def raw_day(task):
    date, ais_root, fuel_dir, sp_path, map_path, complexes = task
    p = find_day(Path(ais_root), date)
    if p is None:
        return None
    df = read_polars(p, ["MMSI", "BaseDateTime", "LAT", "LON", "SOG", "VesselType", "IMO"]).to_pandas()
    df["BaseDateTime"] = pd.to_datetime(df.BaseDateTime)
    df = intervals(df.dropna(subset=["LAT", "LON", "BaseDateTime"]))
    df = df.rename(columns={"LAT": "latitude", "LON": "longitude", "SOG": "sog"})
    df = place(df, map_path)
    df = df[df.complex.isin(complexes)].copy()
    if df.empty:
        return None
    f = fuel_file(fuel_dir, date)
    model = set(pd.read_parquet(f, columns=["mmsi"]).mmsi.dropna().astype("int64")) if f.exists() else set()
    sp = sp_types(sp_path)
    v = df.groupby("MMSI").agg(imo=("IMO", "first"), vt=("VesselType", "max")).reset_index()
    imo = pd.to_numeric(v.imo.astype(str).str.extract(r"(\d{7})")[0], errors="coerce")
    grp = np.where(v.MMSI.isin(model), "model", None)
    by_sp = imo.map(lambda i: sp.get(int(i)) if i == i else None)
    vt = v.vt.fillna(-1).astype(int)
    by_ais = vt.map(AIS_TYPE).where(vt.map(AIS_TYPE).notna(),
                                    np.where(vt.isin(CARGO_TANKER), "cargo or tanker not in model",
                                             np.where(vt <= 0, "unknown", "other")))
    v["group"] = pd.Series(grp).fillna(by_sp).fillna(by_ais).to_numpy()
    df = df.merge(v[["MMSI", "group"]], on="MMSI")
    df["date"] = date
    return (df.groupby(RAW_KEYS, as_index=False)
              .agg(n_messages=("MMSI", "size"), n_mmsi=("MMSI", "nunique"), hours=("hours", "sum"),
                   unobserved_h_cap24=("unobs_h", "sum"), n_gaps=("gap", "sum")))


def raw_ais(a) -> int:
    days = list_days(a.ais)
    if not days:
        print(f"no AIS days in {a.ais}")
        return 1
    complexes = event_complexes(a.exposure)
    print(f"{len(days)} days, {len(complexes)} port complexes", flush=True)
    tasks = [(d, str(a.ais), str(a.fuel), str(a.sp), str(a.tier_map), complexes) for d in days]
    out = [r for r in imap(raw_day, tasks, a.workers) if r is not None]
    if not out:
        print("no AIS messages at the event complexes")
        return 1
    d = pd.concat(out, ignore_index=True).sort_values(RAW_KEYS)
    write(d, a.out, "frontier_raw_ais.csv")
    print(d.groupby("group").hours.sum().sort_values(ascending=False).round(0).to_string())
    return 0


# ------------------------------------------------------------------ vessels
WAIT_PORTS = ["Plaquemines Port District, LA", "South Louisiana, LA, Port of", "New Orleans, LA",
              "Port of Greater Baton Rouge, LA", "Sabine Pass Port Authority, TX", "Port Arthur, TX", "Beaumont, TX"]
WAIT_TIERS = ["anchorage", "offshore_hold"]
VESSEL_COLS = ["mmsi", "imo", "base_date_time", "latitude", "longitude", "sog", "ghg4_class", "interval_h", "co2_t"]
NEXT_DAYS = 14
BERTH_SOG, BERTH_MIN_H = 1.0, 1.0
FREEPORT, DELTA_DAYS = "Port Freeport, TX", ["2020-10-09", "2020-10-10"]
SPELL_COLS = ["SID", "storm", "season", "event_port", "year", "role", "window_start", "window_end", "imo", "mmsi",
              "vclass", "assigned_port", "spell_start", "spell_end", "hours", "anchorage_hours", "co2_t", "destination",
              "berth_start", "ongoing_call_port", "ongoing_call_arrival", "next_call_port", "next_call_arrival"]
FREEPORT_COLS = ["imo", "mmsi", "ghg4_class", "vclass", "tier", "hours", "co2_t", "vessel_co2_t", "previous_call_port",
                 "previous_call_arrival", "previous_call_departure", "next_call_port", "next_call_arrival"]


def runs(df: pd.DataFrame, key: np.ndarray) -> pd.DataFrame:
    """runs of a vessel's consecutive messages with the same non-empty key (df sorted by imo, t)"""
    imo = df.imo.to_numpy()
    new = (imo != np.r_[[-1], imo[:-1]]) | (key != np.r_[[""], key[:-1]])
    x = df.assign(run=np.cumsum(new), key=key)
    return (x[key != ""].groupby(["run", "imo", "key"], as_index=False)
              .agg(mmsi=("mmsi", "first"), vclass=("vclass", "first"), start=("t", "min"), end=("t", "max"),
                   hours=("interval_h", "sum"), co2_t=("co2_t", "sum"),
                   anchorage_hours=("anch_h", "sum") if "anch_h" in x else ("interval_h", "size")))


def vessels_day(task):
    path, map_path, mode, wait_ports, freeport = task
    if not Path(path).exists():
        return None
    df = pd.read_parquet(path, columns=VESSEL_COLS)
    df["vclass"] = df.ghg4_class.map(GHG4_CLASS).fillna("other")
    if mode == "freeport":
        df = place(df.reset_index(drop=True), map_path)
        return df[df.complex == freeport]
    df = df[df.vclass.isin(["tanker", "cargo"]) & df.imo.notna()]
    df = place(df.reset_index(drop=True), map_path)
    df["t"] = pd.to_datetime(df.base_date_time)
    df = df.sort_values(["imo", "t"])
    berth = (df.tier == "port").to_numpy() & (df.sog.to_numpy() < BERTH_SOG)
    b = runs(df, np.where(berth, df.complex.astype(str), ""))
    b = b[b.hours >= BERTH_MIN_H][["imo", "key", "start", "end", "hours"]]
    if mode == "berth":
        return None, b
    waiting = df.tier.isin(WAIT_TIERS).to_numpy() & df.complex.isin(wait_ports).to_numpy()
    keep = df.loc[waiting, "imo"].unique()
    return df[df.imo.isin(keep)], b


def md(ts, y):
    try:
        return ts.replace(year=y)
    except ValueError:
        return None


def calls_at(visits, mmsi, after, until):
    """(call in progress at `after`, first call arriving in (after, until])"""
    v = visits.get(mmsi)
    if v is None:
        return (None, pd.NaT), (None, pd.NaT)
    on = v[(v.arrival <= after) & (v.departure >= after)]
    nx = v[(v.arrival > after) & (v.arrival <= until)]
    return ((on.port.iloc[-1], on.arrival.iloc[-1]) if len(on) else (None, pd.NaT),
            (nx.port.iloc[0], nx.arrival.iloc[0]) if len(nx) else (None, pd.NaT))


def freeport_vessels(a, by_mmsi) -> pd.DataFrame:
    tasks = [(str(fuel_file(a.src, d)), str(a.tier_map), "freeport", a.wait_ports, a.freeport) for d in a.freeport_days]
    fr = [x for x in omap(vessels_day, tasks, min(a.workers, len(tasks))) if x is not None and len(x)]
    if not fr:
        return pd.DataFrame(columns=FREEPORT_COLS)
    fr = pd.concat(fr)
    t0 = pd.Timestamp(min(a.freeport_days))
    g = (fr.groupby(["imo", "mmsi", "ghg4_class", "vclass", "tier"], as_index=False)
           .agg(hours=("interval_h", "sum"), co2_t=("co2_t", "sum")))
    tot = g.groupby("imo").co2_t.sum().rename("vessel_co2_t")
    g = g.merge(tot, on="imo").sort_values(["vessel_co2_t", "co2_t"], ascending=False)
    prev, nxt = [], []
    for m in g.mmsi:
        v = by_mmsi.get(m)
        pv = v[v.arrival < t0].tail(1) if v is not None else pd.DataFrame()
        prev.append((pv.port.iloc[0], pv.arrival.iloc[0], pv.departure.iloc[0]) if len(pv) else (None, pd.NaT, pd.NaT))
        nxt.append(calls_at(by_mmsi, m, t0, t0 + pd.Timedelta(days=NEXT_DAYS))[1])
    g["previous_call_port"], g["previous_call_arrival"], g["previous_call_departure"] = zip(*prev)
    g["next_call_port"], g["next_call_arrival"] = zip(*nxt)
    g["mmsi"] = g.mmsi.astype("Int64")
    return g


def waiting_spells(a, by_mmsi) -> pd.DataFrame:
    ex = pd.read_csv(a.exposure, parse_dates=["exposure_start", "exposure_end"])
    ev = ex[ex.port.isin(a.wait_ports) & (ex.min_dist_km <= 200) & (ex.wind_max_in_window_kt >= 34)
            & (ex.wind_at_closest_kt >= 64)]
    windows = []
    for _, e in ev.iterrows():
        s = e.exposure_end.normalize() + pd.Timedelta(days=1)
        for y in range(2015, 2024):
            ws = md(s, y)
            if ws is not None:
                windows.append((e.SID, e["name"], e.season, e.port, y, ws, ws + pd.Timedelta(days=9)))
    wait_days = sorted({d.strftime("%Y-%m-%d") for w in windows for d in pd.date_range(w[5], w[6])})
    berth_days = sorted({d.strftime("%Y-%m-%d") for w in windows
                         for d in pd.date_range(w[6] + pd.Timedelta(days=1), w[6] + pd.Timedelta(days=NEXT_DAYS + 1))}
                        - set(wait_days))
    print(f"B2: {len(ev)} hurricane events, {len(windows)} windows, {len(wait_days)} days in windows, "
          f"{len(berth_days)} more days for berth stays", flush=True)
    tasks = ([(str(fuel_file(a.src, d)), str(a.tier_map), "wait", a.wait_ports, a.freeport) for d in wait_days]
             + [(str(fuel_file(a.src, d)), str(a.tier_map), "berth", a.wait_ports, a.freeport) for d in berth_days])
    parts = [x for x in omap(vessels_day, tasks, a.workers) if x is not None]
    waits = [m for m, _ in parts if m is not None]
    if not waits:
        return pd.DataFrame(columns=SPELL_COLS)
    M = pd.concat(waits, ignore_index=True)
    B = pd.concat([b for _, b in parts], ignore_index=True).sort_values("start")
    berth_by = {k: g for k, g in B.groupby("imo")}
    rows = []
    for sid, name, season, port, y, ws, we in windows:
        x = M[(M.t >= ws) & (M.t < we + pd.Timedelta(days=1))].sort_values(["imo", "t"])
        if x.empty:
            continue
        x = x.assign(anch_h=np.where(x.tier == "anchorage", x.interval_h, 0.0))
        waiting = x.tier.isin(WAIT_TIERS).to_numpy() & x.complex.isin(a.wait_ports).to_numpy()
        sp = runs(x, np.where(waiting, x.complex.astype(str), ""))
        for r in sp.itertuples(index=False):
            until = r.end + pd.Timedelta(days=NEXT_DAYS)
            bb = berth_by.get(r.imo)
            bb = bb[(bb.start >= r.end) & (bb.start <= until)] if bb is not None else None
            berth = (bb.key.iloc[0], bb.start.iloc[0]) if bb is not None and len(bb) else (None, pd.NaT)
            (on_p, on_a), (nx_p, nx_a) = calls_at(by_mmsi, r.mmsi, r.start, until)
            rows.append(dict(SID=sid, storm=name, season=season, event_port=port, year=y,
                             role="event year" if y == season else "other year", window_start=ws.date(),
                             window_end=we.date(), imo=r.imo, mmsi=r.mmsi, vclass=r.vclass, assigned_port=r.key,
                             spell_start=r.start, spell_end=r.end, hours=r.hours, anchorage_hours=r.anchorage_hours,
                             co2_t=r.co2_t, destination=berth[0] or "no berth within 14 days", berth_start=berth[1],
                             ongoing_call_port=on_p, ongoing_call_arrival=on_a, next_call_port=nx_p,
                             next_call_arrival=nx_a))
    if not rows:
        return pd.DataFrame(columns=SPELL_COLS)
    S = pd.DataFrame(rows)
    S["mmsi"] = S.mmsi.astype("Int64")
    return S


def vessels(a) -> int:
    vis = pd.read_csv(a.visits, parse_dates=["arrival", "departure"])
    vis = vis[vis.is_call].sort_values("arrival")
    by_mmsi = {k: g for k, g in vis.groupby("mmsi")}
    g = freeport_vessels(a, by_mmsi)
    write(g, a.out, "frontier_freeport_delta_vessels.csv")
    S = waiting_spells(a, by_mmsi)
    write(S, a.out, "frontier_waiting_spells.csv")
    if len(S):
        print("event-year hours by destination (next berth):")
        print(S[S.role == "event year"].groupby("destination").hours.sum().sort_values(ascending=False)
              .head(15).round(0).to_string())
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tables", help="distance bands, reception and class 'other' by IMO (B1, B5-B7)")
    t.add_argument("--src", type=Path, required=True, help="directory of fuel parquets")
    r = sub.add_parser("raw-ais", help="every vessel in the raw AIS by zone (B1, B7)")
    r.add_argument("--ais", type=Path, required=True, help="raw AIS directory (as for `fuel`)")
    r.add_argument("--fuel", type=Path, required=True, help="directory of fuel parquets")
    r.add_argument("--sp", type=Path, required=True, help="S&P vessel export (IMO_Number, Shiptype_Level_5)")
    v = sub.add_parser("vessels", help="waiting spells and Freeport vessels (B2, B8)")
    v.add_argument("--src", type=Path, required=True, help="directory of fuel parquets")
    v.add_argument("--visits", type=Path, required=True, help="port_visits.csv of `calls visits`")
    v.add_argument("--wait-ports", type=lambda s: s.split(";"), default=WAIT_PORTS,
                   help="complexes of the waiting spells, separated by ';'")
    v.add_argument("--freeport", default=FREEPORT)
    v.add_argument("--freeport-days", type=lambda s: s.split(","), default=DELTA_DAYS)
    for s in (t, r, v):
        s.add_argument("--tier-map", type=Path, required=True)
        s.add_argument("--exposure", type=Path, required=True)
        s.add_argument("--out", type=Path, required=True)
        s.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    return {"tables": tables, "raw-ais": raw_ais, "vessels": vessels}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
