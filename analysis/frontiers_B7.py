"""B7 - vessels outside the tanker and cargo classes, and vessels outside the fuel model (R1-5, R2-VII).
(a) Ships of class 'other' in the fuel model (registered deadweight), by GHG4 class and S&P ship type
    (Shiptype_Level_5, from the registry file in SP_REGISTRY if set), with their share of 'other' CO2 and of all-ship
    CO2 over all port-days 2015-2023: the 46 ports together, and each of the two service ports.
(b) AIS vessels not in the fuel model, by group (S&P ship type where the IMO matches the registry, AIS ship type
    otherwise), at Gulf ports: ship-hours scored against the normal, storm and after windows of hurricanes.
Writes B7/other_ship_types.csv, B7/vessels_outside_model_gulf.csv.
"""
import os
import numpy as np, pandas as pd
import frontiers as F
import panel

out = F.out_dir("B7")
pairs = F.default_pairs()
ports = pairs.port.unique()
SERVICE = ["Greater Lafourche Port, LA", "Port of Iberia District, LA"]

# ------------------------------------------------------------------ (a)
oth = F.table("other_imo")
oth = oth[oth.complex.isin(ports)]
allco2 = F.table("zone_bands").query("complex in @ports").groupby("complex").co2_t.sum()
sp = os.environ.get("SP_REGISTRY")
if sp and os.path.exists(sp):
    s = pd.read_csv(sp, usecols=["IMO_Number", "Shiptype_Level_5"], encoding="latin-1", low_memory=False)
    s["imo"] = pd.to_numeric(s.IMO_Number, errors="coerce")
    oth = oth.merge(s.dropna(subset=["imo"]).drop_duplicates("imo")[["imo", "Shiptype_Level_5"]], on="imo", how="left")
    oth["sp_shiptype"] = oth.Shiptype_Level_5.fillna("not in registry file")
else:
    oth["sp_shiptype"] = "registry file not given"
rows = []
for scope, d, den in [("46 ports", oth, allco2.sum())] + [(p, oth[oth.complex == p], allco2.get(p, np.nan)) for p in SERVICE]:
    g = d.groupby(["ghg4_class", "sp_shiptype"]).agg(n_ships=("imo", "nunique"), hours=("hours", "sum"), co2_t=("co2_t", "sum"))
    g["share_of_other_co2"] = g.co2_t / g.co2_t.sum()
    g["share_of_all_ship_co2"] = g.co2_t / den
    rows.append(g.reset_index().assign(scope=scope).sort_values("co2_t", ascending=False))
A = pd.concat(rows)[["scope", "ghg4_class", "sp_shiptype", "n_ships", "hours", "co2_t", "share_of_other_co2", "share_of_all_ship_co2"]]
A.to_csv(os.path.join(out, "other_ship_types.csv"), index=False)
pd.set_option("display.width", 220)
for scope in A.scope.unique():
    a = A[A.scope == scope]
    print(f"{scope}: 'other' = {a.share_of_all_ship_co2.sum():.1%} of all-ship CO2")
    print(a.head(8)[["ghg4_class", "sp_shiptype", "n_ships", "share_of_other_co2", "share_of_all_ship_co2"]].round(3).to_string(index=False))

# ------------------------------------------------------------------ (b)
raw = F.table("raw_ais").rename(columns={"group": "vclass"})
L = F.series_run("B1_raw_ais", raw, ["n_messages", "n_mmsi", "hours", "unobserved_h_cap24", "n_gaps"])
L = L[L.port.map(F.is_gulf) & (L.measure == "hours")]
P = F.pooled_series(L, by=("vclass", "zone"), windows=("storm", "after"), classes=["Hurricane ≥64 kt"])
P = P.rename(columns={"vclass": "vessel_group"}).replace({"vessel_group": {"all": "every AIS vessel"}})
P.insert(3, "measure", "ship-hours")
P.to_csv(os.path.join(out, "vessels_outside_model_gulf.csv"), index=False)
print(P[P.zone == "total"].pivot_table(index="vessel_group", columns="window", values=["ratio", "expected"], aggfunc="first").round(2).to_string())
