"""B1 - AIS reception during storms (R1-4, R2-III, R1-11).
Reception counts of each event, day and zone, scored against the normal like any other series:
  ships in the fuel model (frontier_reception): messages, vessels per day, ship-hours, unobserved hours (gaps beyond
  the fill rules: > 6 h moving, > 72 h stationary; all, and capped at 24 h per gap), number of such gaps; each also
  for moving ships (main engine on);
  every AIS vessel (frontier_raw_ais): the same counts by vessel group ('all' = every MMSI in the study region).
If messages fall less than ship-hours in the storm window, receiver loss is not what drives the decline.
Writes B1/reception_model_ships.csv, B1/reception_all_ais.csv, B1/messages_vs_hours.csv, B1/irma_canaveral_daily.csv.
"""
import os
import numpy as np, pandas as pd
import frontiers as F
import panel

out = F.out_dir("B1")
D = panel.load()
rec = F.table("reception")
co2 = F.table("zone_bands").groupby(["date", "complex", "tier"], as_index=False).co2_t.sum()
REC_M = ["n_messages", "n_vessels", "hours", "unobserved_h", "unobserved_h_cap24", "n_gaps", "n_messages_moving",
         "n_vessels_moving", "hours_moving", "unobserved_h_moving", "unobserved_h_cap24_moving", "n_gaps_moving"]
z = rec.merge(co2, on=["date", "complex", "tier"], how="left").fillna({"co2_t": 0.0}).assign(vclass="model ships")
Lm = F.series_run("B1_reception", z, REC_M, D=D)
Pm = F.pooled_series(Lm[Lm.vclass == "all"], by=("zone", "measure"))
Pm.to_csv(os.path.join(out, "reception_model_ships.csv"), index=False)

raw = F.table("raw_ais").rename(columns={"group": "vclass"})
RAW_M = ["n_messages", "n_mmsi", "hours", "unobserved_h_cap24", "n_gaps"]
La = F.series_run("B1_raw_ais", raw, RAW_M, D=D)
Pa = F.pooled_series(La[La.measure != "co2_t"])
Pa = Pa.replace({"vclass": {"all": "all AIS vessels"}})
Pa.to_csv(os.path.join(out, "reception_all_ais.csv"), index=False)

# messages against ship-hours, storm and after windows
def side(P, label, msgs, hrs, ves, unobs, gaps):
    k = ["cyclone_class", "window", "zone"]
    x = P.pivot_table(index=k, columns="measure", values="ratio", aggfunc="first")
    y = pd.DataFrame({"ratio_messages": x[msgs], "ratio_ship_hours": x[hrs], "ratio_vessels": x[ves],
                      "ratio_unobserved_hours": x[unobs], "ratio_gaps": x[gaps]})
    y["messages_per_ship_hour_ratio"] = y.ratio_messages / y.ratio_ship_hours
    e = P.pivot_table(index=k, columns="measure", values="expected", aggfunc="first")
    o = P.pivot_table(index=k, columns="measure", values="observed", aggfunc="first")
    y["unobserved_share_expected"] = e[unobs] / (e[hrs] + e[unobs])
    y["unobserved_share_observed"] = o[unobs] / (o[hrs] + o[unobs])
    return y.reset_index().assign(vessels=label)

C = pd.concat([side(Pm, "ships in the fuel model", "n_messages", "hours", "n_vessels", "unobserved_h_cap24", "n_gaps"),
               side(Pm, "ships in the fuel model, main engine on", "n_messages_moving", "hours_moving", "n_vessels_moving",
                    "unobserved_h_cap24_moving", "n_gaps_moving"),
               side(Pa[Pa.vclass == "all AIS vessels"], "every AIS vessel", "n_messages", "hours", "n_mmsi",
                    "unobserved_h_cap24", "n_gaps")])
C = C[C.window.isin(["storm", "after"])]
C.to_csv(os.path.join(out, "messages_vs_hours.csv"), index=False)
pd.set_option("display.width", 220)
print(C[(C.zone == "total") & C.cyclone_class.isin(["Hurricane ≥64 kt", "All"])].round(3).to_string(index=False))

# Irma at Canaveral, 5-15 September 2017, against the same days of its baseline years
port, sid = "Canaveral Port District, FL", "2017242N16333"
e = panel.events(D, panel.DEFAULT)
e = e[(e.SID == sid) & (e.port == port)].iloc[0]
base = panel.baseline_years(D, port, e.start - pd.Timedelta(days=60), e.end + pd.Timedelta(days=45), 2017, 250)
days = pd.date_range("2017-09-05", "2017-09-15")
rows = []
for y in [2017] + base:
    dd = {panel.md_shift(d, y).strftime("%Y-%m-%d"): d.strftime("%m-%d") for d in days}
    a = rec[(rec.complex == port) & rec.date.isin(dd)].assign(vessels="ships in the fuel model")
    a = a.rename(columns={"n_vessels": "n_vessels_or_mmsi"})[["date", "vessels", "tier", "n_messages", "n_vessels_or_mmsi",
                                                                "hours", "unobserved_h_cap24", "n_gaps"]]
    b = raw[(raw.complex == port) & raw.date.isin(dd)].rename(columns={"vclass": "vessels", "n_mmsi": "n_vessels_or_mmsi"})
    b = b[["date", "vessels", "tier", "n_messages", "n_vessels_or_mmsi", "hours", "unobserved_h_cap24", "n_gaps"]]
    b["vessels"] = "AIS group: " + b.vessels
    x = pd.concat([a, b])
    x["day"] = x.date.map(dd)
    x["year"] = y
    x["year_role"] = "event year" if y == 2017 else "baseline year"
    rows.append(x)
I = pd.concat(rows).rename(columns={"tier": "zone"})
I = I[["year_role", "year", "day", "date", "vessels", "zone", "n_messages", "n_vessels_or_mmsi", "hours", "unobserved_h_cap24", "n_gaps"]]
I.sort_values(["year_role", "year", "date", "vessels", "zone"], ascending=[False, True, True, True, True]).to_csv(
    os.path.join(out, "irma_canaveral_daily.csv"), index=False)
t = I.groupby(["year_role", "day", "vessels"]).n_messages.sum().unstack("vessels").fillna(0)
print("baseline years", base)
print(t.groupby(level=["year_role", "day"]).sum().round(0).to_string())
