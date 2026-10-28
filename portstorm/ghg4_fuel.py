"""
Fuel and CO2 for every AIS message, following the bottom-up method of the Fourth IMO GHG Study 2020
(GHG4). All GHG4 parameters are in ghg4_tables.py, each with the table it comes from.

Ship data come from the S&P Global file (IMO number, StatCode5 ship type, DWT, GT, summer draught).
That file has no engine power, speed, engine type or year of build, so these are filled the way GHG4
fills missing specifications:
  installed main-engine power and design speed  -> Table 35 averages per class and size bin
Ships with DWT 0 in S&P (small craft outside EPA's C3 fleet) are left out unless keep_dwt0 is set.
  year of build                                  -> a registry or the scrubber file if given,
                                                    otherwise estimated from the IMO number
  engine type (slow/medium/high speed, LNG)      -> by ship class and size

Per message:
  phase       Table 16 from speed, main-engine load and distance to port and coast. Below 1 kn the
              port zone map decides between at berth and anchored where the message lies in it; a tanker
              of 120,000 DWT or more stopped in a lightering area is at berth (cargo pumps running).
  main engine Eq. (8): delta_w * P_ref * (draught ratio)^0.66 * (v / v_ref)^3 / (eta_w * eta_f), with
              SOG above 1.5 v_ref replaced by v_ref and load above 1 set to 0.98; when moving, a load of
              at least 2% as in EPA's port inventory guidance (or GHG4's cut-off below 7% MCR)
  aux, boiler Table 17 power for berth, anchored, manoeuvring and sea; small-engine decision tree
  fuel        Table 18 (MDO inside the ECA from 2015, HFO on scrubber ships after fitting), Table 19 SFC,
              the load curve of Eq. (10) on main engines only, Table 21 CO2 factors
  time        the interval to the ship's next message, including the next day's first one; gaps up to
              72 h (stationary) or 6 h (moving) are filled, longer ones reported as unobserved hours

Over the NOAA archive: python -m portstorm fuel (portstorm/fuel.py)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import ghg4_tables as T

NM_PER_RAD = 3440.065
ME_LOAD_FLOOR = 0.02
LIGHTERING_MIN_DWT = 120000


GAP_OBSERVED_H = 3.0
GAP_STATIONARY_MAX_H = 72.0
GAP_MOVING_MAX_H = 6.0
STATIONARY_SOG = 3.0
STATIONARY_DIST_NM = 1.0


LNG_CODES = {"A11A2TN", "A11A2TZ", "A11A2TQ", "B35E2TD", "B35E2TE", "B22E2OG", "B22H2OK"}

def ghg4_class(stat5: str) -> str | None:
    s = str(stat5)
    if s[:1] in ("Y", "Z") or s.startswith("X11D"):
        return None
    p3, p4 = s[:3], s[:4]
    if p3 == "A11":
        return "Liquefied gas tanker"
    if p3 == "A12":
        return "Chemical tanker"
    if p4 in ("A13A", "A13B", "A13E"):
        return "Oil tanker"
    if p4 == "A13C" or p3 == "A14":
        return "Other liquids tankers"
    if p3 in ("A21", "A22", "A23", "A24") or s.startswith("A38H"):
        return "Bulk carrier"
    if p3 in ("A31", "A32") or p4 in ("A38A", "A38B", "A38C", "A38D"):
        return "General cargo"
    if p3 == "A33":
        return "Container"
    if p3 == "A34":
        return "Refrigerated bulk"
    if p4 == "A35B":
        return "Vehicle"
    if p3 == "A35":
        return "Ro-Ro"
    if p3 == "A36":
        return "Ferry-RoPax"
    if p4 == "A37A":
        return "Cruise"
    if p4 == "A37B":
        return "Ferry-pax only"
    if p3 in ("B11", "B12"):
        return "Miscellaneous - fishing"
    if s.startswith("B35E2TF"):
        return "Oil tanker"
    if s in ("B35E2TD", "B35E2TE"):
        return "Liquefied gas tanker"
    if p3 in ("B21", "B22"):
        return "Offshore"
    if p3 == "B32":
        return "Service - tug"
    if p3 in ("B31", "B33", "B34", "B35"):
        return "Service - other"
    if p4 in ("X11A",):
        return "Yacht"
    if p3 == "X11":
        return "Miscellaneous - other"
    return "Miscellaneous - other"


def _bin_from_upper(values, uppers):
    v = np.asarray(values, dtype=float)
    return np.searchsorted(np.asarray(uppers, dtype=float), v, side="right").clip(0, len(uppers) - 1)


def _dwt_thresholds_from_table35(cls):
    avg = np.array([r[0] for r in T.TABLE35[cls]], dtype=float)
    mids = np.sqrt(avg[:-1] * avg[1:])
    return list(mids) + [np.inf]


def size_bin(cls, dwt, gt):
    unit = T.SIZE_UNIT[cls]
    if unit == "dwt":
        return int(_bin_from_upper([dwt], T.SIZE_UPPER[cls])[0])
    if unit == "gt":
        return int(_bin_from_upper([gt], T.SIZE_UPPER[cls])[0])
    return int(_bin_from_upper([dwt], _dwt_thresholds_from_table35(cls))[0])


HSD_CLASSES = {"Yacht", "Service - tug", "Miscellaneous - fishing", "Ferry-pax only"}
MSD_CLASSES = {"Ro-Ro", "Ferry-RoPax", "Cruise", "Other liquids tankers", "Offshore",
               "Service - other", "Miscellaneous - other"}

def engine_class(cls, dwt, built, is_lng):
    if is_lng:
        if built < 2006:
            return "ST"
        if built < 2015:
            return "LNG-Otto-MS"
        return "LNG-Otto-SS"
    if cls in HSD_CLASSES:
        return "HSD"
    if cls in MSD_CLASSES:
        return "MSD"
    if cls in ("Chemical tanker", "Oil tanker") and dwt < 5000:
        return "MSD"
    if cls == "General cargo" and dwt < 10000:
        return "MSD"
    if cls == "Refrigerated bulk" and dwt < 6000:
        return "MSD"
    return "SSD"


def standard_fuel(cls, eng, is_lng):
    if is_lng:
        return "LNG"
    if eng == "HSD":
        return "MDO"
    return "HFO"


_IMO_YEAR_KNOTS = [
    (5000000, 1960), (7000000, 1970), (8000000, 1980), (8300000, 1984), (8700000, 1990),
    (9000000, 1993), (9173068, 1999), (9255380, 2003.5), (9304936, 2006), (9343970, 2007),
    (9391207, 2009), (9428998, 2010), (9458383, 2011), (9487789, 2011), (9528586, 2012),
    (9593132, 2012), (9624960, 2013), (9674561, 2014), (9702065, 2015), (9722799, 2016),
    (9755691, 2017), (9786962, 2018), (9810246, 2018), (9837608, 2019), (9852127, 2020),
    (9865343, 2020), (9883820, 2021), (9909741, 2022), (9937482, 2023), (9958529, 2024),
    (9983889, 2024)]

def build_year_from_imo(imo):
    i = np.asarray(imo, dtype=float)
    x = np.array([k[0] for k in _IMO_YEAR_KNOTS], float)
    y = np.array([k[1] for k in _IMO_YEAR_KNOTS], float)
    yr = np.interp(i, x, y)
    return np.round(np.where((i >= 1000000) & (i < 2000000), 2021, yr)).astype(int)


def _parse_date(s):
    s = pd.Series(s).astype("string").str.strip()
    out = pd.to_datetime(s, format="%d-%b-%Y", errors="coerce")
    for fmt in ("%d-%b-%y", "ISO8601"):
        miss = out.isna()
        if miss.any():
            out = out.fillna(pd.to_datetime(s, format=fmt, errors="coerce"))
    yr = out.dt.year
    return out.where(~(yr > 2030), out - pd.DateOffset(years=100))


LISTING_COLS = ["IMO Number", "Built Date", "SOx Scrubber Status", "SOx Scrubber Retrofit Indicator",
                "SOx Scrubber Retrofit Date"]


def read_scrubber_file(path):
    p = str(path)
    if p.lower().endswith((".xlsx", ".xls")):
        raw = pd.read_excel(path, header=None, dtype=str)
    else:
        import csv
        with open(path, encoding="latin-1", newline="") as fh:
            rows = list(csv.reader(fh))
        w = max(len(r) for r in rows)
        raw = pd.DataFrame([r + [""] * (w - len(r)) for r in rows], dtype=str)
    head = raw.head(30).apply(lambda r: r.astype(str).str.strip().str.lower(), axis=1)
    rows = [i for i in head.index if {"imo number"} <= set(head.loc[i]) or {"imo", "install_date"} <= set(head.loc[i])]
    if not rows:
        raise ValueError(f"{path}: no header row with 'IMO Number' (Clarksons listing) or 'imo, install_date'; "
                         f"first row is {list(raw.iloc[0].astype(str))[:8]}")
    sf = raw.iloc[rows[0] + 1:].copy()
    sf.columns = raw.iloc[rows[0]].astype(str).str.strip()
    out = pd.DataFrame({"imo": pd.to_numeric(sf.get("IMO Number", sf.get("imo")), errors="coerce")})
    if "install_date" in sf.columns:
        out["built"] = np.nan
        out["scrubber_from"] = _parse_date(sf["install_date"]).to_numpy()
    else:
        missing = [c for c in LISTING_COLS if c not in sf.columns]
        if missing:
            raise ValueError(f"{path}: Clarksons listing without columns {missing}")
        bdate = _parse_date(sf["Built Date"])
        fitted = sf["SOx Scrubber Status"].astype(str).str.strip().eq("Fitted").to_numpy()
        retro = sf["SOx Scrubber Retrofit Indicator"].astype(str).str.strip().eq("Y").to_numpy()
        rdate = _parse_date(sf["SOx Scrubber Retrofit Date"])
        start = np.where(retro & rdate.notna().to_numpy(), rdate.to_numpy(), bdate.to_numpy())
        out["built"] = bdate.dt.year.to_numpy()
        out["scrubber_from"] = pd.to_datetime(np.where(fitted, start, np.datetime64("NaT")))
    out = out.dropna(subset=["imo"])
    out["imo"] = out["imo"].astype("int64")
    return out.drop_duplicates("imo").set_index("imo")


def ship_table(sp_file, scrubber_file=None, registry_file=None, keep_dwt0=False) -> pd.DataFrame:
    sp = pd.read_csv(sp_file, low_memory=False)
    sp = sp.rename(columns={"IMO_Number": "imo"})
    sp["imo"] = pd.to_numeric(sp["imo"], errors="coerce").astype("Int64")
    sp = sp.dropna(subset=["imo"]).drop_duplicates("imo")
    sp["cls"] = sp["Stat_Code_5"].map(ghg4_class)
    sp = sp[sp["cls"].notna()].copy()
    sp["dwt"] = pd.to_numeric(sp["DWT"], errors="coerce").fillna(0.0)
    if not keep_dwt0:
        print(f"[static] {int((sp['dwt'] <= 0).sum()):,} ships with DWT 0 left out")
        sp = sp[sp["dwt"] > 0].copy()
    sp["gt"] = pd.to_numeric(sp["GT"], errors="coerce").fillna(0.0)
    sp["t_ref"] = pd.to_numeric(sp["Draught"], errors="coerce")
    sp.loc[sp["t_ref"] <= 0, "t_ref"] = np.nan
    sp["is_lng"] = sp["Stat_Code_5"].isin(LNG_CODES)


    sp["built"] = np.nan
    sp["built_source"] = ""
    sp["scrubber_from"] = pd.NaT
    if registry_file:
        rg = pd.read_csv(registry_file, encoding="latin-1", low_memory=False)
        rg["imo"] = pd.to_numeric(rg["IMO Number"], errors="coerce").astype("Int64")
        rg["b"] = _parse_date(rg["Built Date"]).dt.year
        m = sp["imo"].map(rg.dropna(subset=["imo"]).drop_duplicates("imo").set_index("imo")["b"])
        sp.loc[m.notna(), "built_source"] = "registry"
        sp["built"] = sp["built"].fillna(m)
    if scrubber_file:
        sf = read_scrubber_file(scrubber_file)
        key = sp["imo"].astype("int64")
        m = key.map(sf["built"])
        new = sp["built"].isna() & m.notna()
        sp.loc[new, "built_source"] = "scrubber_fleet"
        sp["built"] = sp["built"].fillna(m)
        sp["scrubber_from"] = key.map(sf["scrubber_from"]).to_numpy()
        print(f"[static] scrubber file: {int(sf['scrubber_from'].notna().sum()):,} fitted ships")
    miss = sp["built"].isna()
    sp.loc[miss, "built"] = build_year_from_imo(sp.loc[miss, "imo"].astype(float))
    sp.loc[miss, "built_source"] = "imo_proxy"
    sp["built"] = sp["built"].astype(int)


    bins, pref, vref, dw, ew = [], [], [], [], []
    modes = {f"{k}_{m}": [] for k in ("bo", "ae") for m in T.MODES}
    engs, fuels = [], []
    for cls, dwt, gt, b, lng in zip(sp["cls"], sp["dwt"], sp["gt"], sp["built"], sp["is_lng"]):
        k = size_bin(cls, dwt, gt)
        bins.append(k)
        _, p, v = T.TABLE35[cls][k]
        pref.append(float(p)); vref.append(float(v))
        dw.append(T.DELTA_W_CRUISE if cls == "Cruise" else T.DELTA_W.get((cls, k), 1.0))
        eta = T.ETA_W.get(cls)
        ew.append(eta[min(k, len(eta) - 1)] if eta else T.ETA_W_DEFAULT)
        row = T.TABLE17[cls][k]
        for j, m in enumerate(T.MODES):
            modes[f"bo_{m}"].append(float(row[j]))
            modes[f"ae_{m}"].append(float(row[4 + j]))
        e = engine_class(cls, dwt, b, lng)
        engs.append(e); fuels.append(standard_fuel(cls, e, lng))
    sp["size_bin"] = np.array(bins) + 1
    sp["p_ref"] = pref
    sp["v_ref"] = vref
    sp["delta_w"] = dw
    sp["eta_w"] = ew
    for c, v in modes.items():
        sp[c] = v
    sp["engine"] = engs
    sp["std_fuel"] = fuels


    small = sp["p_ref"] < T.AE_TREE_OFF_KW
    mid = (sp["p_ref"] >= T.AE_TREE_OFF_KW) & (sp["p_ref"] <= T.AE_TREE_SMALL_KW)
    for m in T.MODES:
        sp.loc[small, f"ae_{m}"] = 0.0
        sp.loc[small, f"bo_{m}"] = 0.0
        sp.loc[mid, f"ae_{m}"] = T.AE_TREE_SMALL_FRAC * sp.loc[mid, "p_ref"]

    keep = ["imo", "cls", "size_bin", "dwt", "gt", "t_ref", "built", "built_source", "engine",
            "std_fuel", "is_lng", "scrubber_from", "p_ref", "v_ref", "delta_w", "eta_w"] + list(modes)
    out = sp[keep].reset_index(drop=True)
    print(f"[static] {len(out):,} propelled ships; year of build from "
          + ", ".join(f"{k}: {v:,}" for k, v in out["built_source"].value_counts().items()))
    return out


def _unit_xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def nearest_nm(lat, lon, ref_lat, ref_lon):
    from scipy.spatial import cKDTree
    tree = cKDTree(_unit_xyz(ref_lat, ref_lon))
    chord, _ = tree.query(_unit_xyz(lat, lon), k=1)
    return 2 * np.arcsin(np.clip(chord / 2, 0, 1)) * NM_PER_RAD


ZONE_IN_PORT = ("port", "berth", "channel")
ZONE_AWAY = ("anchorage", "offshore_hold")


def _cell_key(gy, gx):
    return (np.asarray(gy, np.int64) + 100000) * 1000000 + (np.asarray(gx, np.int64) + 500000)


def load_zone_map(path):
    z = path if isinstance(path, pd.DataFrame) else pd.read_parquet(path, columns=["gy", "gx", "res_deg", "tier"])
    out = []
    for res in sorted(z["res_deg"].unique()):
        s = z[z["res_deg"] == res]
        key = _cell_key(s["gy"].to_numpy(), s["gx"].to_numpy())
        o = np.argsort(key)
        out.append((float(res), key[o], s["tier"].to_numpy()[o]))
    return out


def zone_labels(lat, lon, zone_map):
    lab = np.full(len(lat), "outside", dtype=object)
    todo = np.ones(len(lat), bool)
    for res, keys, tiers in zone_map:
        k = _cell_key(np.round(np.asarray(lat) / res), np.round(np.asarray(lon) / res))
        i = np.searchsorted(keys, k).clip(0, len(keys) - 1)
        hit = todo & (keys[i] == k)
        lab[hit] = tiers[i[hit]]
        todo &= ~hit
    return lab


def _read_points(path):
    pr = pd.read_csv(path, encoding="latin-1")
    la = [c for c in pr.columns if c.lower() in ("lat", "latitude", "arrival_lat")][0]
    lo = [c for c in pr.columns if c.lower() in ("lon", "longitude", "arrival_lon")][0]
    pr = pr[[la, lo]].dropna()
    return pr[la].to_numpy(float), pr[lo].to_numpy(float)


def add_distances(df, ports_file=None, coast_file=None):
    lat, lon = df["latitude"].to_numpy(), df["longitude"].to_numpy()
    if "dist_port_nm" not in df:
        df["dist_port_nm"] = nearest_nm(lat, lon, *_read_points(ports_file)) if ports_file else np.nan
        if "zone" in df:
            z = df["zone"].to_numpy()
            df["dist_port_nm"] = np.where(np.isin(z, ZONE_IN_PORT), 0.0,
                                 np.where(np.isin(z, ZONE_AWAY), np.inf, df["dist_port_nm"]))
    if "dist_coast_nm" not in df and coast_file:
        df["dist_coast_nm"] = nearest_nm(lat, lon, *_read_points(coast_file))
    if "dist_coast_nm" not in df:
        df["dist_coast_nm"] = df["dist_port_nm"]
    return df


def assign_phase(sog, load, d_port, d_coast, tanker):
    sog = np.asarray(sog, float); load = np.asarray(load, float)
    dp = np.asarray(d_port, float); dc = np.asarray(d_coast, float)
    tanker = np.asarray(tanker, bool)
    unknown = np.isnan(dp)
    near = unknown | (dp <= T.PORT_NEAR_NM)
    mid_tanker = tanker & (dp > T.PORT_NEAR_NM) & (dp <= T.PORT_MID_NM)
    coast_near = np.where(np.isnan(dc), True, dc < T.COAST_NEAR_NM)
    cruise = np.where(load > T.LOAD_CRUISE, "normal_cruising", "slow_transit")
    ph = np.where(sog <= T.SOG_BERTH, np.where(near | mid_tanker, "berth", "anchored"),
         np.where(sog <= T.SOG_ANCHOR, "anchored",
         np.where(sog <= T.SOG_MANOEUVRE,
                  np.where(near | mid_tanker | coast_near, "manoeuvring", cruise),
                  np.where(near & ~unknown, "manoeuvring", cruise))))
    return ph


def time_per_message(df):
    g = df.groupby("imo", sort=False)
    t = df["base_date_time"]
    nxt_t = g["base_date_time"].shift(-1)
    gap = (nxt_t - t).dt.total_seconds().to_numpy() / 3600.0
    gap = np.where(np.isnan(gap), 0.0, gap)
    lat, lon, sog = (df[c].to_numpy(float) for c in ("latitude", "longitude", "sog"))
    nlat = g["latitude"].shift(-1).to_numpy(float)
    nlon = g["longitude"].shift(-1).to_numpy(float)
    nsog = g["sog"].shift(-1).to_numpy(float)
    a = _unit_xyz(lat, lon); b = _unit_xyz(np.nan_to_num(nlat), np.nan_to_num(nlon))
    dist = 2 * np.arcsin(np.clip(np.linalg.norm(a - b, axis=1) / 2, 0, 1)) * NM_PER_RAD
    dist = np.where(np.isnan(nlat), 0.0, dist)
    stationary = (sog <= STATIONARY_SOG) & (np.nan_to_num(nsog, nan=sog) <= STATIONARY_SOG)\
                 & (dist < STATIONARY_DIST_NM)
    observed = gap <= GAP_OBSERVED_H
    fill_stat = ~observed & stationary & (gap <= GAP_STATIONARY_MAX_H)
    fill_move = ~observed & ~stationary & (gap <= GAP_MOVING_MAX_H)
    dt = np.where(observed | fill_stat | fill_move, gap, 0.0)
    unobs = np.where(dt == 0.0, gap, 0.0)
    sog_int = np.where(fill_move, 0.5 * (sog + np.nan_to_num(nsog, nan=sog)), sog)
    flag = np.where(observed, "observed", np.where(fill_stat, "filled_stationary",
                    np.where(fill_move, "filled_moving", "unobserved")))
    return dt, unobs, sog_int, flag


def _sfc(engine, fuel, ybin):
    key_fuel = np.where(np.asarray(fuel) == "LSHFO", "HFO", np.asarray(fuel))
    out = np.full(len(key_fuel), np.nan)
    for (e, f), vals in T.SFC_BASE.items():
        m = (np.asarray(engine) == e) & (key_fuel == f)
        if m.any():
            out[m] = np.asarray(vals, float)[ybin[m]]
    return out


def compute(df: pd.DataFrame, static: pd.DataFrame, low_load: str = "epa") -> pd.DataFrame:
    df = df.merge(static, on="imo", how="inner")
    df = df.sort_values(["imo", "base_date_time"]).reset_index(drop=True)
    year = df["base_date_time"].dt.year.to_numpy()

    dt, unobs, sog_int, flag = time_per_message(df)
    df["interval_h"], df["unobserved_h"], df["gap_flag"] = dt, unobs, flag


    v_ref = df["v_ref"].to_numpy()
    v = np.where(sog_int > T.SOG_MAX_FACTOR * v_ref, v_ref, sog_int)
    if "draft" in df:
        dr = pd.to_numeric(df["draft"], errors="coerce").where(lambda x: x > 0)
        day = df["base_date_time"].dt.date
        dr_day = dr.groupby([df["imo"], day]).transform("median")
        ratio = (dr_day / df["t_ref"]).clip(0.3, 1.2).fillna(1.0).to_numpy()
    else:
        ratio = np.ones(len(df))
    p_ref = df["p_ref"].to_numpy()
    p_me = (df["delta_w"].to_numpy() * p_ref * ratio ** T.DRAUGHT_EXP * (v / v_ref) ** T.SPEED_EXP
            / (df["eta_w"].to_numpy() * T.ETA_F))
    load = p_me / p_ref
    over = load > 1.0
    load = np.where(over, T.LOAD_CAP, load)
    p_me = np.where(over, T.LOAD_CAP * p_ref, p_me)


    tanker = df["cls"].isin(T.TANKER_CLASSES).to_numpy()
    phase = assign_phase(sog_int, load, df["dist_port_nm"], df["dist_coast_nm"], tanker)
    if "in_lightering" in df:

        light = (df["in_lightering"].to_numpy(bool) & tanker & (df["dwt"].to_numpy() >= LIGHTERING_MIN_DWT)
                 & (sog_int <= T.SOG_BERTH))
        phase = np.where(light, "berth", phase)
    mode = np.where(np.isin(phase, ["slow_transit", "normal_cruising"]), "sea", phase)
    df["phase"], df["mode"] = phase, mode


    on = np.isin(phase, ["manoeuvring", "slow_transit", "normal_cruising"])
    if low_load == "ghg4":
        on = on & (load >= T.LOAD_MIN)
    else:
        low = on & (load < ME_LOAD_FLOOR)
        load = np.where(low, ME_LOAD_FLOOR, load)
        p_me = np.where(low, ME_LOAD_FLOOR * p_ref, p_me)
    p_me = np.where(on, p_me, 0.0); load = np.where(on, load, 0.0)
    df["sog_used"], df["draught_ratio"], df["me_load"], df["me_kw"] = v, ratio, load, p_me

    p_ae = np.zeros(len(df)); p_bo = np.zeros(len(df))
    for m in T.MODES:
        sel = mode == m
        p_ae[sel] = df.loc[sel, f"ae_{m}"].to_numpy()
        p_bo[sel] = df.loc[sel, f"bo_{m}"].to_numpy()
    df["ae_kw"], df["boiler_kw"] = p_ae, p_bo


    if "in_eca" in df:
        in_eca = df["in_eca"].astype(bool).to_numpy()
    else:
        in_eca = np.ones(len(df), bool)
    scrub = df["scrubber_from"].notna().to_numpy() &\
            (df["base_date_time"] >= df["scrubber_from"].fillna(pd.Timestamp.max)).to_numpy()
    std = df["std_fuel"].to_numpy()
    fuel = np.where((std == "HFO") & in_eca & ~scrub,
                    np.where(year >= T.ECA_MDO_FROM_YEAR, "MDO", "LSHFO"), std)
    df["fuel_type"], df["scrubber_on"], df["in_eca"] = fuel, scrub, in_eca

    ybin = T.year_bin(df["built"].to_numpy())
    eng = df["engine"].to_numpy()
    sfc_me_base = _sfc(eng, fuel, ybin)
    ic = eng != "ST"
    sfc_me = np.where(ic, sfc_me_base * T.load_correction(load), sfc_me_base)
    sfc_ae = _sfc(np.full(len(df), "AUX"), fuel, ybin)
    sfc_bo = _sfc(np.full(len(df), "BOILER"), fuel, ybin)
    pilot = np.array([T.PILOT_MDO_G_PER_KWH.get(e, 0.0) for e in eng])

    df["me_sfc"], df["ae_sfc"], df["boiler_sfc"] = np.where(p_me > 0, sfc_me, 0.0), sfc_ae, sfc_bo
    df["me_fuel_t"] = p_me * sfc_me * dt / 1e6
    df["pilot_fuel_t"] = p_me * pilot * dt / 1e6
    df["ae_fuel_t"] = p_ae * sfc_ae * dt / 1e6
    df["boiler_fuel_t"] = p_bo * sfc_bo * dt / 1e6
    df["fuel_t"] = df[["me_fuel_t", "pilot_fuel_t", "ae_fuel_t", "boiler_fuel_t"]].sum(axis=1)
    cf = pd.Series(fuel).map(T.CF_CO2).to_numpy()
    df["co2_t"] = (df["me_fuel_t"] + df["ae_fuel_t"] + df["boiler_fuel_t"]) * cf\
                    + df["pilot_fuel_t"] * T.CF_CO2["MDO"]
    return df


COLMAP = {"MMSI": "mmsi", "IMO": "imo", "BaseDateTime": "base_date_time", "LAT": "latitude",
          "LON": "longitude", "SOG": "sog", "Draft": "draft", "VesselType": "vessel_type"}

def normalise(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={k: v for k, v in COLMAP.items() if k in df.columns})
    df["imo"] = pd.to_numeric(df["imo"].astype(str).str.replace(r"^IMO", "", regex=True)
                              .str.strip(), errors="coerce").astype("Int64")
    df["base_date_time"] = pd.to_datetime(df["base_date_time"], errors="coerce")
    df["sog"] = pd.to_numeric(df["sog"], errors="coerce")
    df = df.dropna(subset=["imo", "base_date_time", "sog", "latitude", "longitude"])
    df = df[(df["sog"] >= 0) & (df["sog"] < 40)]
    return df


def ship_day_table(df):
    df = df.copy()
    df["date"] = df["base_date_time"].dt.date
    keys = ["date", "imo", "cls", "size_bin", "dwt", "built", "engine", "scrubber_on"]
    hours = df.pivot_table(index=keys, columns="phase", values="interval_h", aggfunc="sum",
                           fill_value=0.0).add_prefix("hours_")
    sums = df.groupby(keys).agg(messages=("sog", "size"), hours_total=("interval_h", "sum"),
                                hours_unobserved=("unobserved_h", "sum"),
                                me_fuel_t=("me_fuel_t", "sum"),
                                pilot_fuel_t=("pilot_fuel_t", "sum"),
                                ae_fuel_t=("ae_fuel_t", "sum"),
                                boiler_fuel_t=("boiler_fuel_t", "sum"),
                                fuel_t=("fuel_t", "sum"), co2_t=("co2_t", "sum"))
    return sums.join(hours).reset_index().rename(columns={"cls": "ghg4_class"})


MESSAGE_COLS = ["mmsi", "imo", "base_date_time", "latitude", "longitude", "sog", "draft", "zone", "ghg4_class",
                "size_bin", "built", "engine", "fuel_type", "scrubber_on", "in_eca", "phase", "mode", "gap_flag", "interval_h",
                "unobserved_h", "me_load", "me_kw", "me_ref_kw", "ae_kw", "boiler_kw", "me_fuel_t", "pilot_fuel_t",
                "ae_fuel_t", "boiler_fuel_t", "fuel_t", "co2_t"]
SUMMARY_COLS = ("me_fuel_t", "pilot_fuel_t", "ae_fuel_t", "boiler_fuel_t", "fuel_t", "co2_t", "unobserved_h")
FILES = {"msg": "ghg4_fuel_msg_{date}.parquet", "ship_day": "ghg4_fuel_ship_day_{date}.csv",
         "day": "ghg4_fuel_day_{date}.csv"}


def first_messages(ais):
    return ais.sort_values("base_date_time").groupby("imo", sort=False).head(1)


def load_lightering(path):
    import shapely
    from shapely.geometry import shape
    feats = json.loads(Path(path).read_text())["features"]
    g = shapely.union_all([shape(f["geometry"]) for f in feats])
    shapely.prepare(g)
    return g


def process_day(ais, static, lookahead=None, ports_file=None, coast_file=None, zone_map=None, lightering=None,
                low_load="epa"):
    ais = ais[ais["imo"].isin(static["imo"])]
    if lookahead is not None and len(lookahead):
        la = lookahead[lookahead["imo"].isin(static["imo"])].copy()
        la["_lookahead"] = True
        ais = pd.concat([ais, la], ignore_index=True)
    else:
        ais = ais.copy()
    if zone_map is not None:
        ais["zone"] = zone_labels(ais["latitude"].to_numpy(), ais["longitude"].to_numpy(), zone_map)
    ais = add_distances(ais, ports_file=ports_file, coast_file=coast_file)
    if lightering is not None:
        import shapely
        ais["in_lightering"] = shapely.contains_xy(lightering, ais["longitude"].to_numpy(), ais["latitude"].to_numpy())
    df = compute(ais, static, low_load=low_load)
    if "_lookahead" in df:
        df = df[df["_lookahead"].isna()].drop(columns="_lookahead").reset_index(drop=True)
    df["ghg4_class"] = df["cls"]
    df["me_ref_kw"] = df["p_ref"]
    return df


def write_outputs(df, out_dir, date):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df[[c for c in MESSAGE_COLS if c in df]].to_parquet(out_dir / FILES["msg"].format(date=date), index=False)
    ship_day_table(df).to_csv(out_dir / FILES["ship_day"].format(date=date), index=False)
    summary = pd.DataFrame([{"date": date, "messages": len(df), "ships": df["imo"].nunique(),
                             **{c: df[c].sum() for c in SUMMARY_COLS}}])
    summary.to_csv(out_dir / FILES["day"].format(date=date), index=False)
    return summary
