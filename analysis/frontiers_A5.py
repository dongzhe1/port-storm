"""A5 - Port Freeport during Delta (2020) (R1-12).
Storm-window ship-hours and CO2 by zone and ship class, observed and expected (default normal, class normals
rescaled to the all-ship normal as in step 02), at Freeport and at the neighbouring Gulf ports over Freeport's
Delta storm window (9-10 October 2020).
Writes A5/delta_storm_window_by_zone_class.csv and A5/delta_events_at_these_ports.csv.
"""
import os
import numpy as np, pandas as pd
import frontiers as F
import panel

out = F.out_dir("A5")
D = panel.load()
o = panel.DEFAULT
ev = panel.events(D, o)
e = ev[(ev.port == "Port Freeport, TX") & (ev.SID == "2020279N16284")].iloc[0]
PORTS = ["Port Freeport, TX", "Houston Port Authority, TX", "Galveston, TX", "Texas City, TX", "Port Arthur, TX",
         "Beaumont, TX", "Lake Charles Harbor District, LA"]
cols = {f"{v}|{t}|{m}" for v in panel.CLS4 + ["all"] for t in panel.TIERS + ["total"] for m in ("hours", "co2_t")}
rows = []
for c in PORTS:
    Fc = panel.complex_frame(c, D)
    lo_d, hi_d = e.start - pd.Timedelta(days=o["pre"]), e.end + pd.Timedelta(days=o["post"])
    base = panel.baseline_years(D, c, lo_d, hi_d, e.start.year, o["excl_km"])
    r, _ = panel.score(Fc, e.start, e.end, e.start.year, base, o, cols=cols)
    R = pd.DataFrame(r).assign(SID=e.SID, port=c, placebo_year=np.nan)
    R = panel.apply_factors_results(R, panel.class_factors(R))
    R = R[R.phase == "storm"].assign(window=f"{e.start.date()} to {e.end.date()}", baseline_years=" ".join(map(str, base)))
    rows.append(R[["port", "window", "baseline_years", "vclass", "tier", "measure", "obs", "expected", "delta", "ratio"]])
T = pd.concat(rows, ignore_index=True)
T["measure"] = T.measure.replace({"co2_t": "co2_t", "hours": "ship_hours"})
T.sort_values(["port", "measure", "tier", "vclass"]).to_csv(os.path.join(out, "delta_storm_window_by_zone_class.csv"), index=False)

_, W0 = F.cached_run("default", D=D)
own = ev[(ev.SID == e.SID) & ev.port.isin(PORTS)][["port", "start", "end", "min_dist_km", "wind_at_closest_kt"]]
w = W0[(W0.SID == e.SID) & (W0.window == "storm") & (W0.zone == "total")][["port", "obs_co2", "exp_co2", "obs_hours", "exp_hours"]]
own = own.merge(w, on="port", how="left").assign(co2_ratio=lambda x: x.obs_co2 / x.exp_co2, hours_ratio=lambda x: x.obs_hours / x.exp_hours)
own.to_csv(os.path.join(out, "delta_events_at_these_ports.csv"), index=False)
pd.set_option("display.width", 200)
print(T[(T.vclass == "all") & (T.tier == "total")].round(1).to_string(index=False))
print(own.round(3).to_string(index=False))
