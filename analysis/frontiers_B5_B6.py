"""B5 and B6 - emissions by distance from the port, and the size of the study region (R1-1, R2-V).
The tier map has no outer limit for open water: every cell is assigned to its nearest port complex, and 34% of
study-region CO2 at the 46 ports is in cells more than 100 km from the port polygon (B5/distance_band_shares.csv).
The ring 100-200 km is therefore already inside the study region, as open water. Distance is the map's distance of
the cell to the nearest port polygon (frontier_zone_bands). Each region is scored as its own series with the normal
of the paper, for the 339 events of the paper.
  B5  0-100 km, the ring 100-200 km and beyond 200 km, against all distances (the study region of the paper).
  B6  the study region cut at 50, 100, 150 and 200 km. A cut drops the cells beyond it, whatever their zone: at 50 km
      the offshore holding areas 50-100 km go. Beyond 100 km no cell is an offshore holding area (HOLD_KM = 100), and
      moving HOLD_KM would need a new map; at 150 and 200 km the zones are those of the paper.
Writes B5/distance_band_shares.csv, B5/ring_pooled.csv, B5/ring_summary.csv, B6/region_size_pooled.csv.
"""
import os
import numpy as np, pandas as pd
import frontiers as F
import panel

o5, o6 = F.out_dir("B5"), F.out_dir("B6")
D = panel.load()
ports = F.default_pairs().port.unique()
b = F.table("zone_bands")
b = b[b.complex.isin(ports)].groupby(["date", "complex", "tier", "band"], as_index=False)[["hours", "co2_t"]].sum()
ORDER = ["0-25", "25-50", "50-100", "100-150", "150-200", "200-300", ">300"]

sh = b.groupby(["band", "tier"])[["hours", "co2_t"]].sum()
sh = (sh / sh.sum()).reset_index().rename(columns={"tier": "zone", "hours": "share_of_ship_hours", "co2_t": "share_of_co2"})
sh["band"] = pd.Categorical(sh.band, ORDER, ordered=True)
sh.sort_values(["band", "zone"]).to_csv(os.path.join(o5, "distance_band_shares.csv"), index=False)

REGIONS = {"within 50 km": ORDER[:2], "within 100 km": ORDER[:3], "within 150 km": ORDER[:4], "within 200 km": ORDER[:5],
           "all distances (paper)": ORDER, "ring 100-200 km": ORDER[3:5], "beyond 200 km": ORDER[5:]}
z = pd.concat([b[b.band.isin(v)].assign(vclass=k) for k, v in REGIONS.items()], ignore_index=True)
z = z.groupby(["date", "complex", "tier", "vclass"], as_index=False)[["hours", "co2_t"]].sum()
L = F.series_run("B5_B6_regions", z, ["hours", "co2_t"], D=D)
L = L[L.vclass != "all"].rename(columns={"vclass": "region"})
L["measure"] = L.measure.replace({"co2_t": "co2"})
P = F.pooled_series(L, by=("region", "zone", "measure"))

ring = ["within 100 km", "ring 100-200 km", "beyond 200 km", "all distances (paper)"]
R = P[P.region.isin(ring) & P.zone.isin(["total", "offshore"])]
R.to_csv(os.path.join(o5, "ring_pooled.csv"), index=False)
S = R[(R.zone == "total")].pivot_table(index=["cyclone_class", "window", "measure"], columns="region",
                                         values=["delta", "ratio", "expected"], aggfunc="first")
S.columns = [f"{v}: {r}" for v, r in S.columns]
S = S.reset_index()
S["delta: within 100 km + ring"] = S["delta: within 100 km"] + S["delta: ring 100-200 km"]
S["ratio: within 200 km"] = P[(P.region == "within 200 km") & (P.zone == "total")].set_index(
    ["cyclone_class", "window", "measure"]).ratio.reindex(pd.MultiIndex.from_frame(S[["cyclone_class", "window", "measure"]])).to_numpy()
S.to_csv(os.path.join(o5, "ring_summary.csv"), index=False)

cuts = ["within 50 km", "within 100 km", "within 150 km", "within 200 km", "all distances (paper)"]
T = P[P.region.isin(cuts)].copy()
T["region"] = pd.Categorical(T.region, cuts, ordered=True)
T.sort_values(["region", "cyclone_class", "window", "zone", "measure"]).to_csv(os.path.join(o6, "region_size_pooled.csv"), index=False)

pd.set_option("display.width", 220)
print(sh.pivot_table(index="band", columns="zone", values="share_of_co2", observed=False).mul(100).round(1).to_string())
h = T[(T.zone == "total") & (T.measure == "co2") & T.cyclone_class.isin(["Hurricane ≥64 kt", "All"])]
print(h.pivot_table(index=["cyclone_class", "window"], columns="region", values="ratio", observed=False).round(3).to_string())
x = S[(S.cyclone_class == "Hurricane ≥64 kt") & (S.measure == "co2")]
print(x[["window"] + [c for c in S.columns if c.startswith(("delta", "ratio"))]].round(3).T.to_string())
