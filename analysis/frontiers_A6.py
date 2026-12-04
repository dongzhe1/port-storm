"""A6 - quick checks (R1-10, R1-11).
R1-10: zone shares of study-region CO2 (and ship-hours) over all port-days 2015-2023 of the 46 study ports, and of the
expected (baseline) CO2 pooled over the 339 events and over the 67 hurricane events, by window.
R1-11: Irma (2017) at Canaveral Port District, 5-15 September, daily rows of emissions_by_zone (all zones and classes)
and port_daily_gaps.csv, and the same calendar days in the event's baseline years.
Writes A6/zone_shares.csv, A6/irma_canaveral_zones_daily.csv, A6/irma_canaveral_gaps_daily.csv.
"""
import os
import pandas as pd
import frontiers as F
import panel

out = F.out_dir("A6")
D = panel.load()
_, W0 = F.cached_run("default", D=D)
ports = W0.port.unique()
z = D["z"][D["z"].complex.isin(ports)]
rows = []
for m, lab in (("co2_t", "co2"), ("hours", "ship_hours")):
    s = z.groupby("tier", observed=True)[m].sum()
    s = s / s.sum()
    rows += [dict(basis="all port-days 2015-2023, 46 study ports", window="", measure=lab, zone=t, share=v) for t, v in s.items()]
for cls in ["All", "Hurricane ≥64 kt"]:
    d = W0[W0.zone.isin(panel.TIERS) & ((W0.intensity == cls) | (cls == "All"))]
    for w, x in [("prep + storm + after (Table S2 shares)", d[d.window.isin(["prep", "storm", "after"])])] + \
                [(w, d[d.window == w]) for w in ("storm", "after", "event30")]:
        for m, lab in (("exp_co2", "co2"), ("exp_hours", "ship_hours")):
            s = x.groupby("zone")[m].sum(); s = s / s.sum()
            rows += [dict(basis=f"expected (baseline), {'339 events' if cls == 'All' else '67 hurricane events'}", window=w,
                          measure=lab, zone=t, share=v) for t, v in s.items()]
S = pd.DataFrame(rows)
S.to_csv(os.path.join(out, "zone_shares.csv"), index=False)
print(S[S.measure == "co2"].pivot_table(index=["basis", "window"], columns="zone", values="share").round(3).to_string())

PORT, SID = "Canaveral Port District, FL", "2017242N16333"
ev = panel.events(D, panel.DEFAULT)
e = ev[(ev.port == PORT) & (ev.SID == SID)].iloc[0]
o = panel.DEFAULT
base = panel.baseline_years(D, PORT, e.start - pd.Timedelta(days=o["pre"]), e.end + pd.Timedelta(days=o["post"]), 2017, o["excl_km"])
years = [2017] + base
dates = {pd.Timestamp(f"{y}-09-{d:02d}") for y in years for d in range(5, 16)}
zb = []
for ch in pd.read_csv(os.path.join(panel.TIER, "emissions_by_zone.csv"), parse_dates=["date"], chunksize=2_000_000,
                      usecols=["date", "complex", "tier", "vclass", "n_messages", "n_vessels_in_cell", "hours", "fuel_t", "co2_t"]):
    zb.append(ch[(ch.complex == PORT) & ch.date.isin(dates)])
Z = pd.concat(zb).groupby(["date", "tier", "vclass"], as_index=False)[["n_messages", "n_vessels_in_cell", "hours", "fuel_t", "co2_t"]].sum()
Z.insert(1, "year_role", Z.date.dt.year.map(lambda y: "event year" if y == 2017 else "baseline year"))
Z.to_csv(os.path.join(out, "irma_canaveral_zones_daily.csv"), index=False)
G = pd.read_csv(os.path.join(panel.ROOT, "port_daily_gaps.csv"), parse_dates=["date"])
G = G[(G.port == PORT) & G.date.isin(dates)].sort_values("date")
G.insert(1, "year_role", G.date.dt.year.map(lambda y: "event year" if y == 2017 else "baseline year"))
G.to_csv(os.path.join(out, "irma_canaveral_gaps_daily.csv"), index=False)
print("storm window", e.start.date(), e.end.date(), "baseline years", base)
print(Z[Z.date.dt.year == 2017].groupby("date")[["n_messages", "hours", "co2_t"]].sum().round(1).to_string())
print(G[G.date.dt.year == 2017].round(3).to_string(index=False))
