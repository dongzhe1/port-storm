"""B3 - arrival-management scenario, revised (R1-2, R2-IV, R2-V).
Starts from jit_pairs.csv of step 05 (net excess waiting hours H and normal open-water main-engine fuel per hour f of
tankers and cargo ships, per event) and the model variants of arrival.py: v1.0.0 (1 - r^2), revised main engine only
(SFC at low load with the 2% floor), revised (plus generator and boiler fuel at sea-mode power for the hours moved to
the approach), revised with boilers at waiting power (economizer bound). Inputs per event from tiers/me_load_by_zone.csv.
Fuel saved = main-engine saving - added generator and boiler fuel, pooled per cyclone class and floored at zero as in
step 05; 95% intervals from 1,000 draws of cyclones (the draws of step 05, so v1.0.0 reproduces its v1.0.0 run).
Excess waiting fuel inside the study region is reported apart (B3/excess_waiting_fuel.csv).
Writes B3/arrival_scenarios.csv, B3/leave_one_port_out.csv, B3/excess_waiting_fuel.csv, B3/event_inputs.csv.
"""
import os
import numpy as np, pandas as pd
import arrival
import frontiers as F
import panel
from panel import OUT

out = F.out_dir("B3")
CF, PRICES = arrival.CF, (450, 650, 900)
BASE = ["SID", "port", "window", "vclass", "net_excess_wait_h", "wait_h_obs", "wait_h_exp", "net_excess_wait_fuel_t",
        "f_main_t_per_h", "storm", "season", "intensity"]
J = pd.read_csv(os.path.join(OUT, "jit_pairs.csv"))[BASE]
TOP5 = pd.read_csv(os.path.join(OUT, "rev_intervention_concentration.csv")).set_index("ports").loc[5, "port_list"].split("; ")
WIN = arrival.WIN
J = arrival.add_inputs(J)
J.to_csv(os.path.join(out, "event_inputs.csv"), index=False)


# ------------------------------------------------------------------ scenarios
VARIANTS = arrival.VARIANTS
GRID = [(T, W) for T in (24, 72, 120) for W in (12, 24, 48)]
FLOORS = (0.6, 0.7, 0.8)


def totals(d, T, W, floor, variant):
    """SID-level sums of [H, main saved, generator added, boiler added] (t)"""
    me, ae, bo = arrival.event_fuel(d, T, W, floor, variant)
    x = pd.DataFrame({"SID": d.SID.to_numpy(), "h": d.net_excess_wait_h.to_numpy(), "me": me, "ae": ae, "bo": bo})
    return x.groupby("SID")[["h", "me", "ae", "bo"]].sum()


def scenario_rows(d, label, idx):
    rows = []
    for T, W in GRID:
        for floor in FLOORS:
            for v in VARIANTS:
                G = totals(d, T, W, floor, v)
                net = (G.me - G.ae - G.bo).to_numpy()
                B = net[idx].sum(axis=1)
                fuel = max(0.0, net.sum())
                lo, hi = np.maximum(0, np.percentile(B, [2.5, 97.5]))
                r = dict(subset=label, n_pairs=d[["SID", "port"]].drop_duplicates().shape[0], T_h=T, W_h=W, speed_floor=floor,
                         model=v, net_excess_wait_h=G.h.sum(), main_engine_fuel_saved_t=G.me.sum(),
                         generator_fuel_added_t=G.ae.sum(), boiler_fuel_added_t=G.bo.sum(), fuel_saved_t=fuel,
                         fuel_lo=lo, fuel_hi=hi, co2_saved_t=fuel * CF, co2_lo=lo * CF, co2_hi=hi * CF)
                for p in PRICES:
                    r[f"cost_saved_usd_{p}"], r[f"cost_lo_usd_{p}"], r[f"cost_hi_usd_{p}"] = fuel * p, lo * p, hi * p
                rows.append(r)
    return rows


rng = np.random.default_rng(1)                       # the draws of step 05, in its group order
sc = []
groups = list(J.groupby(["window", "intensity"])) + [((w, "All storms"), J[J.window == w]) for w in WIN]
for (w, g), d in groups:
    nS = d.SID.nunique()
    idx = rng.integers(0, nS, size=(1000, nS))
    sc += [r | dict(window=w, intensity=g) for r in scenario_rows(d, "all events of the class", idx)]
H = J[(J.window == "queue") & (J.intensity == panel.INT_LABELS[2])]
h5 = H[H.port.isin(TOP5)]
idx5 = np.random.default_rng(2).integers(0, h5.SID.nunique(), size=(1000, h5.SID.nunique()))
sc += [r | dict(window="queue", intensity=panel.INT_LABELS[2]) for r in scenario_rows(h5, "five targeted ports", idx5)]
S = pd.DataFrame(sc)
lead = ["window", "intensity", "subset", "n_pairs", "model", "speed_floor", "T_h", "W_h"]
S = S[lead + [c for c in S.columns if c not in lead]]
S.to_csv(os.path.join(out, "arrival_scenarios.csv"), index=False)

# leave one port out, hurricanes, queue window: 24 h and 72 h approach with 24 h less waiting
lo_rows = []
for T in (24, 72):
    for v in VARIANTS:
        for port in [None] + sorted(H.port.unique()):
            d = H if port is None else H[H.port != port]
            G = totals(d, T, 24, 0.6, v)
            lo_rows.append(dict(T_h=T, W_h=24, speed_floor=0.6, model=v, port_left_out=port or "none",
                                n_pairs=d[["SID", "port"]].drop_duplicates().shape[0],
                                co2_saved_t=max(0.0, (G.me - G.ae - G.bo).sum()) * CF))
LO = pd.DataFrame(lo_rows)
LO.to_csv(os.path.join(out, "leave_one_port_out.csv"), index=False)

# excess waiting fuel inside the study region, apart from the approach-leg savings
ex = []
for (w, g), d in groups:
    G = d.groupby("SID")[["net_excess_wait_h", "net_excess_wait_fuel_t"]].sum()
    B = G.to_numpy()[np.random.default_rng(3).integers(0, len(G), size=(1000, len(G)))].sum(axis=1)
    (hl, hh), (fl, fh) = np.percentile(B[:, 0], [2.5, 97.5]), np.percentile(B[:, 1], [2.5, 97.5])
    ex.append(dict(window=w, intensity=g, n_pairs=d[["SID", "port"]].drop_duplicates().shape[0],
                   net_excess_wait_h=G.net_excess_wait_h.sum(), wait_h_lo=hl, wait_h_hi=hh,
                   net_excess_wait_fuel_t=G.net_excess_wait_fuel_t.sum(), fuel_lo=fl, fuel_hi=fh,
                   net_excess_wait_co2_t=G.net_excess_wait_fuel_t.sum() * CF))
pd.DataFrame(ex).to_csv(os.path.join(out, "excess_waiting_fuel.csv"), index=False)

pd.set_option("display.width", 250)
q = S[(S.window == "queue") & (S.intensity == panel.INT_LABELS[2]) & (S.speed_floor == 0.6) & (S.W_h == 24) & S.T_h.isin([24, 72])]
print(q[["subset", "T_h", "model", "main_engine_fuel_saved_t", "generator_fuel_added_t", "boiler_fuel_added_t", "co2_saved_t", "co2_lo", "co2_hi"]].round(0).to_string(index=False))
print(J[(J.window == "queue") & (J.intensity == panel.INT_LABELS[2])].groupby("vclass")[["load_baseline", "d_ae_t_per_h", "d_boiler_t_per_h", "f_main_t_per_h"]].median().round(3).to_string())
c = S[(S.window == "queue") & (S.intensity == panel.INT_LABELS[2]) & (S.subset == "all events of the class") & (S.T_h == 72) & (S.W_h == 24)]
print(c.pivot_table(index="model", columns="speed_floor", values="co2_saved_t").round(0).to_string())
print(LO[LO.model == "revised"].groupby("T_h").co2_saved_t.agg(["min", "max"]).round(0).to_string())
