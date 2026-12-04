"""Arrival-management fuel model, shared by step 05 and frontiers_B3.py.

A ship that would wait W hours covers its T-hour approach in T + W hours at speed ratio r = max(T / (T + W), floor); it
absorbs a = (T / r - T) / W of the wait. Per hour of net excess waiting and per tonne of the event's main-engine fuel per
open-water hour f:
  v1.0.0     main-engine fuel saved T (1 - r^2) / W (propeller law); generator and boiler fuel unchanged.
  revised    main-engine fuel on the approach x (L' / L) (1 / r) SFC(L') / SFC(L), L' = max(L r^3, 2%) (the load floor of
             the fuel model), SFC the GHG4 load curve (Eq. 10); = r^2 SFC(L r^3) / SFC(L) above the floor. L = hour-weighted
             main-engine load of moving ships of the class in the port's open water, same calendar days of the event's
             baseline years. The a W hours moved from waiting to the approach burn generator and boiler fuel at GHG4
             Table 17 sea-mode power instead of the modelled waiting-zone power; the change per hour is that of the
             class's waiting-zone hours at the port in the event year. Missing L or hotel change: national class median.
  revised, main engine only      without the generator and boiler change.
  revised, economizer bound      boilers kept at waiting-zone power on the approach.
W = "upper" removes all excess waiting: the limit of small W per ship, 2 (v1.0.0) or 2 + 3 L SFC'(L) / SFC(L) (revised)
per hour, with a = 1.
Inputs: tiers/me_load_by_zone.csv of the pipeline (`portstorm load`).
"""
import os
import numpy as np, pandas as pd
import panel

CF, LOAD_FLOOR, SPEED_FLOOR = 3.114, 0.02, 0.6
WAIT = ["anchorage", "offshore_hold"]
WIN = {"queue": lambda s, e: pd.date_range(e + pd.Timedelta(days=1), e + pd.Timedelta(days=10)),
       "event30": lambda s, e: pd.date_range(s - pd.Timedelta(days=2), e + pd.Timedelta(days=30))}
VARIANTS = ["v1.0.0", "revised, main engine only", "revised", "revised, economizer bound"]


def sfc(L):
    return 0.455 * L ** 2 - 0.710 * L + 1.280        # ghg4_tables.load_correction


def dsfc(L):
    return 0.910 * L - 0.710


def add_inputs(J, D=None, path=None):
    """J (jit_pairs) + baseline open-water load and hotel-fuel change per moved hour for each event x window x class"""
    D = D or panel.load()
    o = panel.DEFAULT
    ml = pd.read_csv(path or os.path.join(panel.TIER, "me_load_by_zone.csv"), parse_dates=["date"])
    off = ml[ml.tier == "offshore"].groupby(["complex", "vclass", "date"])[["load_x_hours", "on_hours"]].sum()
    wt = ml[ml.tier.isin(WAIT)].groupby(["complex", "vclass", "date"])[
        ["hours", "ae_fuel_t", "boiler_fuel_t", "ae_fuel_sea_t", "boiler_fuel_sea_t"]].sum()
    ev = panel.events(D, o)[["SID", "port", "start", "end"]]
    rows = []
    for e in J[["SID", "port", "window", "vclass"]].merge(ev, on=["SID", "port"]).itertuples(index=False):
        days = WIN[e.window](e.start, e.end)
        base = panel.baseline_years(D, e.port, e.start - pd.Timedelta(days=o["pre"]), e.end + pd.Timedelta(days=o["post"]),
                                    e.start.year, o["excl_km"], o["drop_years"])
        bd = [d2 for y in base for d2 in (panel.md_shift(d, y) for d in days) if d2 is not None]
        a = off.reindex(pd.MultiIndex.from_product([[e.port], [e.vclass], bd])).sum()
        w = wt.reindex(pd.MultiIndex.from_product([[e.port], [e.vclass], days])).sum()
        rows.append(dict(SID=e.SID, port=e.port, window=e.window, vclass=e.vclass,
                         open_water_on_hours_baseline=a.on_hours,
                         load_baseline=a.load_x_hours / a.on_hours if a.on_hours > 0 else np.nan,
                         waiting_hours_event_year=w.hours,
                         d_ae_t_per_h=(w.ae_fuel_sea_t - w.ae_fuel_t) / w.hours if w.hours > 0 else np.nan,
                         d_boiler_t_per_h=(w.boiler_fuel_sea_t - w.boiler_fuel_t) / w.hours if w.hours > 0 else np.nan))
    X = pd.DataFrame(rows)
    for c in ["load_baseline", "d_ae_t_per_h", "d_boiler_t_per_h"]:
        X[c + "_filled"] = X[c].isna()
        X[c] = X[c].fillna(X.vclass.map(X.groupby("vclass")[c].median()))
    return J.merge(X, on=["SID", "port", "window", "vclass"], how="left")


def per_hour(d, T, W, floor=SPEED_FLOOR, variant="revised"):
    """main-engine fuel saved, generator and boiler fuel added, per hour of net excess waiting and per t/h of f"""
    n = len(d)
    if W == "upper":
        a = 1.0
        if variant == "v1.0.0":
            return np.full(n, 2.0), np.zeros(n), np.zeros(n)
        L = d.load_baseline.to_numpy()
        me = 2 + 3 * L * dsfc(L) / sfc(L)
    else:
        r = max(T / (T + W), floor)
        a = (T / r - T) / W
        if variant == "v1.0.0":
            return np.full(n, T * (1 - r ** 2) / W), np.zeros(n), np.zeros(n)
        L = d.load_baseline.to_numpy()
        L2 = np.maximum(L * r ** 3, LOAD_FLOOR)
        me = T * (1 - (L2 / L) / r * sfc(L2) / sfc(L)) / W
    if variant == "revised, main engine only":
        return me, np.zeros(n), np.zeros(n)
    f = d.f_main_t_per_h.to_numpy()
    ae = a * d.d_ae_t_per_h.to_numpy() / f
    bo = np.zeros(n) if variant == "revised, economizer bound" else a * d.d_boiler_t_per_h.to_numpy() / f
    return me, ae, bo


def event_fuel(d, T, W, floor=SPEED_FLOOR, variant="revised"):
    """per row (t): main-engine fuel saved, generator fuel added, boiler fuel added"""
    me, ae, bo = per_hour(d, T, W, floor, variant)
    hf = d.net_excess_wait_h.to_numpy() * d.f_main_t_per_h.to_numpy()
    return hf * me, hf * ae, hf * bo
