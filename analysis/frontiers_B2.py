"""B2 - where vessels waiting on the Lower Mississippi and Sabine-Neches were heading (R1-4).
Waiting spells of tankers and cargo ships in the anchorage and offshore-holding cells of Plaquemines, South Louisiana,
New Orleans, Baton Rouge, Sabine Pass, Port Arthur and Beaumont (frontier_waiting_spells, hurricane/scripts/
frontier_vessels.py), in the after window of the 19 hurricane events of these ports and on the same dates of every
other year. Destination:
  berth  the complex of the vessel's first berth stay (< 1 kn in berth cells, >= 1 h) starting after the spell ends,
         within 14 days (main definition);
  call   the vessel's first port call (port_calls.py, visits of >= 4 h) arriving after the spell starts, within 14 days
         of its end. The anchorages lie inside the port polygons, so a vessel that waits and then berths at the same
         port is still in its first call and gets the call after that.
Excess by destination: the excess waiting CO2 of each event (step 12, rev_intervention_events: tankers and cargo,
anchorage + offshore hold, after window) is split as observed x the event-year destination shares minus expected x the
destination shares of the event's baseline years. The ranking replaces the excess of the seven ports by these
destination amounts; the other ports keep their excess.
Writes B2/assigned_by_destination.csv, excess_by_destination.csv, port_ranking.csv.
"""
import os
import numpy as np, pandas as pd
import panel
import frontiers as F

out = F.out_dir("B2")
D = panel.load()
o = panel.DEFAULT
NOB, NOC = "no berth within 14 days", "no new call within 14 days"
SEVEN = ["Plaquemines Port District, LA", "South Louisiana, LA, Port of", "New Orleans, LA", "Port of Greater Baton Rouge, LA",
         "Sabine Pass Port Authority, TX", "Port Arthur, TX", "Beaumont, TX"]
TOP5 = ["Plaquemines Port District, LA", "Galveston, TX", "Lake Charles Harbor District, LA",
        "Sabine Pass Port Authority, TX", "Port of Greater Baton Rouge, LA"]

S = F.table("waiting_spells")
S = S[S.assigned_port == S.event_port].copy()
S["dest_berth"] = S.destination
S["dest_call"] = S.next_call_port.fillna(NOC)
I = pd.read_csv(os.path.join(panel.OUT, "rev_intervention_events.csv"))
H = I[I.intensity == panel.INT_LABELS[2]].copy()
ev = panel.events(D, o).set_index(["SID", "port"])

# baseline years of each event, as in the panel
rows = []
for (sid, port), g in S.groupby(["SID", "event_port"]):
    e = ev.loc[(sid, port)]
    Y = e.start.year
    base = panel.baseline_years(D, port, e.start - pd.Timedelta(days=o["pre"]), e.end + pd.Timedelta(days=o["post"]),
                                Y, o["excl_km"], o["drop_years"])
    rows.append(dict(SID=sid, event_port=port, Y=Y, base=base))
B = pd.DataFrame(rows)
S = S.merge(B, on=["SID", "event_port"])
S["period"] = np.where(S.year == S.Y, "event year", np.where([y in b for y, b in zip(S.year, S.base)], "baseline", "other"))
S = S[S.period != "other"]
S["n_base"] = S.base.str.len()
w = np.where(S.period == "baseline", 1.0 / S.n_base, 1.0)          # baseline: mean per baseline year
S["hours_w"], S["co2_w"] = S.hours * w, S.co2_t * w

# assigned port x destination, observed and baseline mean per year
T = []
for d in ("berth", "call"):
    g = S.groupby(["assigned_port", f"dest_{d}", "period"]).agg(hours=("hours_w", "sum"), co2_t=("co2_w", "sum"),
                                                                spells=("imo", "size"), vessels=("imo", "nunique"))
    g = g.unstack("period").fillna(0)
    g.columns = [f"{m}_{p.replace(' ', '_')}" for m, p in g.columns]
    g = g.reset_index().rename(columns={f"dest_{d}": "destination"}).assign(definition=d)
    T.append(g)
T = pd.concat(T, ignore_index=True)
T = T[["definition", "assigned_port", "destination", "hours_event_year", "co2_t_event_year", "spells_event_year",
       "vessels_event_year", "hours_baseline", "co2_t_baseline"]].rename(columns={
           "hours_baseline": "hours_baseline_mean_per_year", "co2_t_baseline": "co2_t_baseline_mean_per_year"})
T = T.sort_values(["definition", "assigned_port", "co2_t_event_year"], ascending=[True, True, False])
T.to_csv(os.path.join(out, "assigned_by_destination.csv"), index=False, float_format="%.6g")

# excess by destination, event by event
X = []
for (sid, port), g in S.groupby(["SID", "event_port"]):
    h = H[(H.SID == sid) & (H.port == port)]
    if h.empty:
        continue
    obs, exp = h.obs_wait_co2.iloc[0], h.exp_wait_co2.iloc[0]
    for d in ("berth", "call"):
        so = g[g.period == "event year"].groupby(f"dest_{d}").co2_t.sum()
        sb = g[g.period == "baseline"].groupby(f"dest_{d}").co2_t.sum()
        so = so / so.sum() if so.sum() > 0 else so
        sb = sb / sb.sum() if sb.sum() > 0 else sb
        for k in so.index.union(sb.index):
            X.append(dict(definition=d, SID=sid, storm=h.storm.iloc[0], event_port=port, destination=k,
                          observed=obs * so.get(k, 0.0), expected=exp * sb.get(k, 0.0)))
X = pd.DataFrame(X)
X["excess"] = X.observed - X.expected
chk = X.groupby(["definition", "SID", "event_port"]).excess.sum().reset_index().merge(
    H[["SID", "port", "x_wait_co2"]], left_on=["SID", "event_port"], right_on=["SID", "port"])
assert np.allclose(chk.excess, chk.x_wait_co2, atol=1e-6), "destination split does not add up to the event excess"
E = X.groupby(["definition", "destination"])[["observed", "expected", "excess"]].sum().reset_index()
E = E.sort_values(["definition", "excess"], ascending=[True, False])
E.to_csv(os.path.join(out, "excess_by_destination.csv"), index=False, float_format="%.6g")

# ranking: the seven ports' excess moved to the destinations
paper = H.groupby("port").x_wait_co2.sum()
R = pd.DataFrame({"excess_paper_t": paper})
R["rank_paper"] = R.excess_paper_t.rank(ascending=False, method="first")
for d in ("berth", "call"):
    moved = paper.drop([p for p in SEVEN if p in paper.index], errors="ignore")
    add = E[E.definition == d].set_index("destination").excess
    r = moved.add(add, fill_value=0.0)
    R = R.join(r.rename(f"excess_{d}_t"), how="outer")
    real = R[f"excess_{d}_t"].where(~R.index.isin([NOB, NOC]))
    R[f"rank_{d}"] = real.rank(ascending=False, method="first")
R["excess_paper_t"] = R.excess_paper_t.where(R.index.isin([NOB, NOC]), R.excess_paper_t.fillna(0.0))
R["in_paper_top5"] = R.index.isin(TOP5)
R = R.sort_values("excess_berth_t", ascending=False).rename_axis("port").reset_index()
R.to_csv(os.path.join(out, "port_ranking.csv"), index=False, float_format="%.6g")

pd.set_option("display.width", 250)
ev_obs = S[S.period == "event year"]
print(f"{H.port.isin(SEVEN).sum()} hurricane events of the seven ports, {S.groupby(['SID', 'event_port']).ngroups} with waiting spells; event-year spells {len(ev_obs):,}, {ev_obs.co2_t.sum():,.0f} t CO2 "
      f"(step 12: {H[H.port.isin(SEVEN)].obs_wait_co2.sum():,.0f} t)")
for d in ("berth", "call"):
    t = T[T.definition == d]
    same = t[t.assigned_port == t.destination].co2_t_event_year.sum() / t.co2_t_event_year.sum()
    print(f"{d}: event-year CO2 with destination = assigned port {same:.0%}")
print(T[T.definition == "berth"].groupby("assigned_port").apply(
    lambda g: g.nlargest(4, "co2_t_event_year")[["destination", "co2_t_event_year", "co2_t_baseline_mean_per_year"]]).round(0).to_string())
print(E.round(0).to_string(index=False))
print(R[R.rank_berth.le(10) | R.rank_call.le(10) | R.rank_paper.le(10)].round(0).to_string(index=False))
