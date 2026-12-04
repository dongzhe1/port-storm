"""B4 - storm weather penalty on main-engine fuel in open water (R1-1, R2-III).
tiers/weather_penalty.csv (`portstorm weather penalty`: Kwon 2008 speed loss from ERA5 10 m wind, P_storm = P / (1 -
dV/V)^3 on top of eta_w and eta_f, at most 98% MCR) gives open-water main-engine fuel and CO2 with and without the
penalty, by day x complex x vessel class, on the storm window +- 2 days of every event and on the same calendar days of
every other year 2015-2023. The penalty is added to the open-water CO2 and main-engine fuel of the tier panel on these
days (panel.weather_penalty_z; all other days are unchanged), and both versions are scored with the panel normal for
the 339 events.
Baseline years get the penalty of their own (mostly calm) weather on the same days, so the normal carries it too.
Writes B4/penalty_pooled.csv, extra_fuel_by_type.csv, weather_exposure.csv, block_coefficients.csv.
"""
import os, shutil
import numpy as np, pandas as pd
import panel
import frontiers as F

out = F.out_dir("B4")
D = panel.load()
o = panel.DEFAULT
HUR = panel.INT_LABELS[2]
w = pd.read_csv(os.path.join(panel.TIER, "weather_penalty.csv"), parse_dates=["date"])
shutil.copy(os.path.join(panel.TIER, "weather_penalty_cb.csv"), os.path.join(out, "block_coefficients.csv"))

# ------------------------------------------------------------------ panel with and without the penalty
meas = ["hours", "co2_t", "me_fuel_t"]
cols = ["date", "complex", "tier", "vclass"] + meas
L = {k: F.series_run(f"B4_{k}", z[cols], meas, D=D) for k, z in (("calm", D["z"]), ("penalty", panel.weather_penalty_z(D)))}
P = []
for k, l in L.items():
    l = l[(l.vclass == "all") & l.zone.isin(["total", "offshore"]) & l.measure.isin(["co2_t", "me_fuel_t"])]
    P.append(F.pooled_series(l, by=("zone", "measure"), windows=("prep", "storm", "after", "event30")).assign(model=k))
P = pd.concat(P, ignore_index=True)
key = ["cyclone_class", "window", "zone", "measure", "n_events"]
T = P[P.model == "calm"].drop(columns="model").merge(P[P.model == "penalty"].drop(columns="model"), on=key,
                                                    suffixes=("_calm", "_penalty"))
T["change_pp"] = 100 * (T.ratio_penalty - T.ratio_calm)
T.to_csv(os.path.join(out, "penalty_pooled.csv"), index=False, float_format="%.6g")

# ------------------------------------------------------------------ extra main-engine fuel by ship type
ev = panel.events(D, o).merge(F.default_pairs()[["SID", "port", "intensity"]], on=["SID", "port"])
rows = []
for e in ev.itertuples(index=False):
    Y = e.start.year
    base = panel.baseline_years(D, e.port, e.start - pd.Timedelta(days=o["pre"]), e.end + pd.Timedelta(days=o["post"]),
                                Y, o["excl_km"], o["drop_years"])
    k = (e.end - e.start).days + 1
    for y in [Y] + base:
        for r in range(-2, k + 2):
            d = panel.md_shift(e.start + pd.Timedelta(days=r), y)
            if d is not None:
                rows.append((e.SID, e.port, e.intensity, "event year" if y == Y else "baseline", len(base), d, r, k))
M = pd.DataFrame(rows, columns=["SID", "port", "intensity", "period", "n_base", "date", "rel_day", "k"])
M["window"] = np.where((M.rel_day >= 0) & (M.rel_day < M.k), "storm", "storm +- 2 days")
X = M.merge(w.rename(columns={"complex": "port"}), on=["date", "port"])
X["wgt"] = np.where(X.period == "baseline", 1.0 / X.n_base, 1.0)          # baseline: mean per baseline year
V = ["hours", "hours_penalty_applied", "hours_bn8_plus", "hours_capped", "hours_no_wind", "hours_no_registry_size",
     "hours_course_fallback", "me_fuel_t", "me_fuel_storm_t", "co2_t", "co2_storm_t"]
X[V] = X[V].mul(X.wgt, axis=0)
fuel, expo = [], []
for cls in (HUR, "All"):
    x = X if cls == "All" else X[X.intensity == cls]
    for win, xx in (("storm", x[x.window == "storm"]), ("storm +- 2 days", x)):
        g = xx.groupby(["period", "ghg4_class"])[["me_fuel_t", "me_fuel_storm_t"]].sum()
        g.loc[("event year", "All types"), :] = g.loc["event year"].sum().to_numpy()
        g.loc[("baseline", "All types"), :] = g.loc["baseline"].sum().to_numpy()
        g["extra_me_fuel_t"] = g.me_fuel_storm_t - g.me_fuel_t
        g["extra_pct"] = 100 * g.extra_me_fuel_t / g.me_fuel_t
        g = g.unstack("period")
        g.columns = [f"{m}_{p.replace(' ', '_')}" for m, p in g.columns]
        fuel.append(g.reset_index().assign(cyclone_class=cls, window=win))
        h = xx.groupby("period")[V].sum()
        for c in ("hours_penalty_applied", "hours_bn8_plus", "hours_capped", "hours_no_wind", "hours_no_registry_size",
                  "hours_course_fallback"):
            h[f"share_{c[6:]}"] = h[c] / h.hours
        expo.append(h.reset_index().assign(cyclone_class=cls, window=win, n_events=xx[["SID", "port"]].drop_duplicates().shape[0]))
Fu = pd.concat(fuel, ignore_index=True)
Fu = Fu[["cyclone_class", "window", "ghg4_class", "me_fuel_t_event_year", "extra_me_fuel_t_event_year", "extra_pct_event_year",
         "me_fuel_t_baseline", "extra_me_fuel_t_baseline", "extra_pct_baseline"]].rename(columns={
             "me_fuel_t_baseline": "me_fuel_t_baseline_mean_per_year",
             "extra_me_fuel_t_baseline": "extra_me_fuel_t_baseline_mean_per_year"})
Fu = Fu.sort_values(["cyclone_class", "window", "extra_me_fuel_t_event_year"], ascending=[False, True, False])
Fu.to_csv(os.path.join(out, "extra_fuel_by_type.csv"), index=False, float_format="%.6g")
Ex = pd.concat(expo, ignore_index=True)
Ex.to_csv(os.path.join(out, "weather_exposure.csv"), index=False, float_format="%.6g")

pd.set_option("display.width", 250)
print(T[T.window.isin(["storm", "event30"]) & T.cyclone_class.isin([HUR, "All"])]
      [["cyclone_class", "window", "zone", "measure", "ratio_calm", "lo_calm", "hi_calm", "ratio_penalty", "lo_penalty",
        "hi_penalty", "change_pp", "delta_calm", "delta_penalty"]].round(3).to_string(index=False))
print(Fu[Fu.cyclone_class == HUR].round(1).to_string(index=False))
print(Ex[["cyclone_class", "window", "period", "n_events", "hours", "share_penalty_applied", "share_bn8_plus", "share_capped",
          "share_no_wind", "share_no_registry_size", "share_course_fallback"]].round(4).to_string(index=False))
