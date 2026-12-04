"""B8 - vessels in Freeport's study region during Delta (R1-12).
Storm window 9-10 October 2020. Every ship of the fuel model in the study region of Port Freeport on these days, by
zone, with its previous and next port call (port_calls.py: visits of at least 4 h), from frontier_freeport_delta_vessels.
Writes B8/freeport_delta_top10.csv (the 10 ships with the most CO2) and B8/freeport_delta_vessels.csv (all).
"""
import os
import pandas as pd
import frontiers as F

out = F.out_dir("B8")
V = F.table("freeport_delta_vessels")
V["zone"] = V.tier
g = V.groupby(["imo", "mmsi", "ghg4_class", "vclass"]).agg(
    hours=("hours", "sum"), co2_t=("co2_t", "sum"),
    zones=("zone", lambda s: "; ".join(f"{z} {c:.1f} t" for z, c in sorted(zip(s, V.loc[s.index, "co2_t"]), key=lambda x: -x[1]))),
    main_zone=("zone", lambda s: V.loc[s.index].sort_values("co2_t").zone.iloc[-1]),
    previous_call_port=("previous_call_port", "first"), previous_call_departure=("previous_call_departure", "first"),
    next_call_port=("next_call_port", "first"), next_call_arrival=("next_call_arrival", "first")).reset_index()
g = g.sort_values("co2_t", ascending=False)
g.to_csv(os.path.join(out, "freeport_delta_vessels.csv"), index=False)
g.head(10).to_csv(os.path.join(out, "freeport_delta_top10.csv"), index=False)
pd.set_option("display.width", 250)
print(f"{len(g)} ships, {g.co2_t.sum():.0f} t CO2; top 10 = {g.head(10).co2_t.sum() / g.co2_t.sum():.0%}")
print(g.head(10)[["imo", "ghg4_class", "main_zone", "hours", "co2_t", "previous_call_port", "previous_call_departure", "next_call_port"]].round(1).to_string(index=False))
print(g.groupby("main_zone").co2_t.sum().round(0).to_string())
