"""A1 - normal without 2020-2021 (R1-3).
Run A: panel option drop_years=(2020, 2021); events of 2020 and 2021 stay, their baselines come from the other years,
events left with fewer than three baseline years drop out. Run B: run A without the events of 2020 and 2021.
Writes A1/pooled_ratios.csv (Table S2 layout), A1/robust_normals_rows.csv, A1/events_kept.csv.
"""
import os
import pandas as pd
import frontiers as F

out = F.out_dir("A1")
R0, W0 = F.cached_run("default")
RA, WA = F.cached_run("drop_2020_2021", opts=dict(drop_years=(2020, 2021)))
RB, WB = RA[~RA.season.isin([2020, 2021])], WA[~WA.season.isin([2020, 2021])]
RUNS = [("default", R0, W0), ("A: baselines without 2020-2021", RA, WA), ("B: A, and events of 2020-2021 dropped", RB, WB)]
pd.concat([F.pooled_table(W, label=n) for n, _, W in RUNS]).to_csv(os.path.join(out, "pooled_ratios.csv"), index=False)
pd.concat([F.normals_rows(R, n) for n, R, _ in RUNS]).to_csv(os.path.join(out, "robust_normals_rows.csv"), index=False)
pd.concat([F.class_counts(W, n) for n, _, W in RUNS]).to_csv(os.path.join(out, "events_kept.csv"), index=False)
print(pd.concat([F.class_counts(W, n) for n, _, W in RUNS]).to_string(index=False))
