"""A2 - other cyclones in the event year (R1-3).
Flags from panel.overlap_flags: (a) another cyclone within 250 km of the port whose exposure period overlaps the
event-year reference window (days 45 to 11 before the storm window); (b) another event's storm window inside
this event's full window (day -2 to day 30 after the storm window). Pooled results without the events flagged (a),
(b) and either, in the layout of A1.
Writes A2/event_flags.csv, A2/pooled_ratios.csv, A2/robust_normals_rows.csv, A2/events_kept.csv,
A2/window_overlap_definitions.csv.
"""
import os
import pandas as pd
import frontiers as F
import panel

out = F.out_dir("A2")
D = panel.load()
R0, W0 = F.cached_run("default")
FL = panel.overlap_flags(D)
ev = W0[["SID", "port", "season", "intensity"]].drop_duplicates(["SID", "port"])
FL = ev.merge(FL, on=["SID", "port"], how="left")
FL.to_csv(os.path.join(out, "event_flags.csv"), index=False)

# how the count of (b) depends on which other cyclones count
defs = []
for name, kw in [("other events of the port (eye <= 200 km, >= 34 kt), storm window inside (used)", {}),
                 ("other events of the port, storm window overlapping", dict(window_rule="overlap")),
                 ("other cyclones within 250 km, storm window inside", dict(window_other="near")),
                 ("any other cyclone within 500 km, storm window inside", dict(window_other="any"))]:
    f = ev.merge(panel.overlap_flags(D, **kw), on=["SID", "port"], how="left")
    h = W0[(W0.window == "storm") & (W0.zone == "total") & (W0.intensity == "Hurricane ≥64 kt")]
    h = h.merge(f[["SID", "port", "window_overlap"]], on=["SID", "port"])
    k = h[~h.window_overlap]
    defs.append(dict(definition=name, events_flagged=int(f.window_overlap.sum()),
                     hurricanes_flagged=int(f[f.intensity == "Hurricane ≥64 kt"].window_overlap.sum()),
                     hurricane_storm_co2_ratio_all=h.obs_co2.sum() / h.exp_co2.sum(),
                     hurricane_storm_co2_ratio_unflagged=k.obs_co2.sum() / k.exp_co2.sum()))
pd.DataFrame(defs).to_csv(os.path.join(out, "window_overlap_definitions.csv"), index=False)
print(pd.DataFrame(defs).round(3).to_string(index=False))

key = lambda d, m: d.merge(FL.loc[m, ["SID", "port"]], on=["SID", "port"])
RUNS = [("all events", FL.SID.notna()), ("without (a) reference-window overlap", ~FL.ref_overlap),
        ("without (b) event-window overlap", ~FL.window_overlap), ("without (a) or (b)", ~FL.ref_overlap & ~FL.window_overlap)]
pd.concat([F.pooled_table(key(W0, m), label=n) for n, m in RUNS]).to_csv(os.path.join(out, "pooled_ratios.csv"), index=False)
pd.concat([F.normals_rows(key(R0, m), n) for n, m in RUNS]).to_csv(os.path.join(out, "robust_normals_rows.csv"), index=False)
C = pd.concat([F.class_counts(key(W0, m), n) for n, m in RUNS])
C.to_csv(os.path.join(out, "events_kept.csv"), index=False)
print(C.to_string(index=False))
