"""A3 - mean-based seasonal index and placebo drift (R1-3, R2-IV).
Placebo dates (panel.run(placebo=True)) and observed events under stat="median" (default) and stat="mean".
Writes A3/placebo_ratios.csv (class x window x zone x measure, both statistics), A3/observed_waiting_zones.csv
(anchorages, offshore holding areas and both together, after window and whole event, both statistics),
A3/zero_days_and_index_ratio.csv (share of baseline days with zero CO2; sum of median-based over mean-based expected
CO2) and A3/placebo_adjusted_excess.csv (waiting-zone excess CO2, raw and net of the placebo ratio).
"""
import os
import numpy as np, pandas as pd
import frontiers as F
import panel

out = F.out_dir("A3")
D = panel.load()
_, W0 = F.cached_run("default", D=D)
_, Wm = F.cached_run("mean", opts=dict(stat="mean"), D=D)
_, P0 = F.cached_run("placebo_median", placebo=True, D=D)
_, Pm = F.cached_run("placebo_mean", opts=dict(stat="mean"), placebo=True, D=D)

pd.concat([F.pooled_table(P0, label="median (default)"), F.pooled_table(Pm, label="mean")]).to_csv(
    os.path.join(out, "placebo_ratios.csv"), index=False)
Z = ["anchorage", "offshore_hold", "waiting"]
obs = pd.concat([F.pooled_table(W0, label="median (default)", zones=Z, windows=("after", "event30")),
                 F.pooled_table(Wm, label="mean", zones=Z, windows=("after", "event30"))])
obs.to_csv(os.path.join(out, "observed_waiting_zones.csv"), index=False)

# share of baseline days with zero CO2 in the zone, over the window, pooled over events and their baseline years
o = panel.DEFAULT
ev = panel.events(D, o).merge(W0[["SID", "port", "intensity"]].drop_duplicates(["SID", "port"]), on=["SID", "port"])
frames, cnt = {}, {}
for _, e in ev.iterrows():
    c = e.port
    if c not in frames:
        frames[c] = panel.complex_frame(c, D)
    Fc = frames[c]
    lo_d, hi_d = e.start - pd.Timedelta(days=o["pre"]), e.end + pd.Timedelta(days=o["post"])
    base = panel.baseline_years(D, c, lo_d, hi_d, e.start.year, o["excl_km"])
    k = (e.end - e.start).days + 1
    for w, f in F.LIMITS.items():
        a, b = (int(x) for x in f(np.array([k])))
        days = pd.date_range(e.start + pd.Timedelta(days=a), e.start + pd.Timedelta(days=b))
        for z in Z:
            zz = F.WAIT if z == "waiting" else [z]
            cols = [f"all|{t}|co2_t" for t in zz if f"all|{t}|co2_t" in Fc]
            for y in base:
                dy = [panel.md_shift(d, y) for d in days]
                dy = [d for d in dy if d is not None]
                v = Fc.loc[dy, cols].sum(axis=1).to_numpy() if cols else np.zeros(len(dy))
                for g in (e.intensity, "All"):
                    s = cnt.setdefault((g, z, w), [0, 0])
                    s[0] += int((v <= 0).sum()); s[1] += len(v)
rows = []
for (g, z, w), (n0, n) in cnt.items():
    a = W0[(W0.zone == z) & (W0.window == w) & ((W0.intensity == g) | (g == "All"))].exp_co2.sum()
    b = Wm[(Wm.zone == z) & (Wm.window == w) & ((Wm.intensity == g) | (g == "All"))].exp_co2.sum()
    rows.append(dict(cyclone_class=g, zone=z, window=w, baseline_days=n, zero_co2_days=n0, zero_share=n0 / n,
                     expected_co2_median=a, expected_co2_mean=b, median_over_mean=a / b))
pd.DataFrame(rows).sort_values(["cyclone_class", "zone", "window"]).to_csv(os.path.join(out, "zero_days_and_index_ratio.csv"), index=False)

# waiting-zone excess over the whole event, raw and net of the placebo ratio: obs - exp x placebo ratio
rows = []
for stat, W, P in [("median (default)", W0, P0), ("mean", Wm, Pm)]:
    for g in F.CLASSES:
        for z in Z:
            sel = lambda d: d[(d.zone == z) & (d.window == "event30") & ((d.intensity == g) | (g == "All"))]
            w, p = sel(W), sel(P)
            pr = p.obs_co2.sum() / p.exp_co2.sum()
            rows.append(dict(statistic=stat, cyclone_class=g, zone=z, events=F.pairs_n(w), observed_co2=w.obs_co2.sum(),
                             expected_co2=w.exp_co2.sum(), ratio=w.obs_co2.sum() / w.exp_co2.sum(), placebo_ratio=pr,
                             excess_co2_raw=w.obs_co2.sum() - w.exp_co2.sum(),
                             excess_co2_net_of_placebo=w.obs_co2.sum() - pr * w.exp_co2.sum()))
X = pd.DataFrame(rows); X.to_csv(os.path.join(out, "placebo_adjusted_excess.csv"), index=False)
pd.set_option("display.width", 220)
print(X[X.zone == "waiting"].round(3).to_string(index=False))
