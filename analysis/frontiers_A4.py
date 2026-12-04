"""A4 - exact permutation p-values for every pooled row, and the wide offshore-holding interval (R2-IV).
Permutation as in 06_robustness.py (2,000 draws, one placebo year per event), extended from the 8 headline rows to
class x window x zone x measure. q_bh_table_s2 applies Benjamini-Hochberg to the 122 rows of Table S2 (zones for
prep, storm and after; study region for every window; all cyclones for the study region only); q_bh_all_rows to every
row written here.
Hurricane offshore holding areas, after window: events with nonzero baseline traffic, each event's excess CO2 and
share of the pooled excess, and the pooled ratio without the largest event.
Writes A4/permutation_p_values.csv, A4/offshore_hold_after_hurricanes_events.csv, A4/offshore_hold_after_hurricanes_summary.csv.
"""
import os
import numpy as np, pandas as pd
import frontiers as F

out = F.out_dir("A4")
_, W0 = F.cached_run("default")
_, P0 = F.cached_run("placebo_median", placebo=True)
T = F.permutation(W0, P0)
s2 = (T.zone == "total") | ((T.cyclone_class != "All") & (T.window != "event30") & T.zone.isin(F.TIERS))
T["in_table_s2"] = s2
T["q_bh_table_s2"] = np.nan
T.loc[s2, "q_bh_table_s2"] = F.bh(T.loc[s2, "p_perm"])
T.to_csv(os.path.join(out, "permutation_p_values.csv"), index=False)
print(f"{int(s2.sum())} Table S2 rows, {len(T)} rows in all")

H = W0[(W0.intensity == "Hurricane ≥64 kt") & (W0.zone == "offshore_hold") & (W0.window == "after")].copy()
H["excess_co2"] = H.obs_co2 - H.exp_co2
H["nonzero_baseline"] = H.exp_hours > 0
Hn = H[H.nonzero_baseline].sort_values("excess_co2", ascending=False)
Hn["share_of_pooled_excess"] = Hn.excess_co2 / Hn.excess_co2.sum()
Hn[["SID", "port", "season", "obs_hours", "exp_hours", "obs_co2", "exp_co2", "excess_co2", "share_of_pooled_excess"]].to_csv(
    os.path.join(out, "offshore_hold_after_hurricanes_events.csv"), index=False)
top = Hn.iloc[0]
rest = Hn.iloc[1:]
loo = [(Hn.drop(i).obs_co2.sum() / Hn.drop(i).exp_co2.sum()) for i in Hn.index]
S = pd.DataFrame([dict(hurricane_events=F.pairs_n(H), events_nonzero_baseline=len(Hn), pooled_ratio=Hn.obs_co2.sum() / Hn.exp_co2.sum(),
                       pooled_excess_co2=Hn.excess_co2.sum(), largest_event=f"{top.SID} {top.port}", largest_event_excess_co2=top.excess_co2,
                       largest_event_share=top.share_of_pooled_excess, ratio_without_largest=rest.obs_co2.sum() / rest.exp_co2.sum(),
                       leave_one_out_min=min(loo), leave_one_out_max=max(loo))])
S.to_csv(os.path.join(out, "offshore_hold_after_hurricanes_summary.csv"), index=False)
print(S.round(3).T.to_string())
