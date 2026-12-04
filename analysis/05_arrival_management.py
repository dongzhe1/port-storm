"""Step 5 - recovery arrival management (Methods, 'Recovery arrival management'; Fig. 4, Supplementary Table 4).
If queued tankers and cargo ships had been given later arrival times after reopening and slowed down on the
approach instead of waiting in anchorages and offshore holding areas, how much fuel, CO2 and air pollution
would have been avoided?
Net excess waiting hours = observed minus normal ship-hours in anchorages and offshore holding areas, summed over
the window (queue = ten days after the storm window; event30 = whole event) and pooled over the events of a
cyclone class before flooring at zero; 95% intervals from resampling cyclones.
A ship on an approach of T hours that would wait W hours instead covers the same distance in T + W hours, with a speed
floor of 60% of service speed. Main-engine fuel per hour is the event's normal open-water value for that ship class
(national class median if missing). The fuel model is set by ARRIVAL_MODEL (arrival.py):
  revised (default)  main-engine fuel on the approach x r^2 SFC(L r^3) / SFC(L) with the 2% load floor, L the
                     baseline open-water load of the class at the port; the hours moved from waiting to the approach
                     burn generator and boiler fuel at sea-mode power. Net saving = main-engine saving minus the added
                     generator and boiler fuel. The excess fuel burned while waiting inside the study region is
                     reported apart from the saving.
  v1.0.0             the submitted version: main-engine fuel falls by 1 - (T/(T+W))^2 (propeller law); generator and
                     boiler fuel unchanged, only moved from the anchorage to the approach.
Scenarios: T in {24, 72, 120} h, W in {12, 24, 48} h and all excess waiting, fuel USD {450, 650, 900} per t;
CO2 = fuel x 3.114. jit_pairs.csv also carries each event's saving in the central case (T = 72 h, W = 24 h).
Writes jit_pairs.csv, jit_scenarios.csv.
"""
import os
import numpy as np, pandas as pd
from panel import OUT
import arrival

MODEL = os.environ.get("ARRIVAL_MODEL", "revised")
if MODEL not in ("revised", "v1.0.0"):
    raise SystemExit(f"ARRIVAL_MODEL={MODEL}: use revised or v1.0.0")

Dd = pd.read_csv(os.path.join(OUT, "panel_daily.csv.gz"))
P = pd.read_csv(os.path.join(OUT, "panel_pairs.csv"))
CF = 3.114
SPEED_FLOOR = 0.6
WIN = {"queue": lambda k: (k, k + 9), "event30": lambda k: (-2, k + 29)}
rows = []
for (sid, port), d in Dd.groupby(["SID", "port"]):
    k = int(d.k_days.iloc[0]); d = d.set_index("rel_day")
    for w, f in WIN.items():
        a, b = f(k)
        for v in ["tanker", "cargo"]:
            s = lambda kind, t, m: d[f"{kind}:{v}|{t}|{m}"].loc[a:b].sum() if f"{kind}:{v}|{t}|{m}" in d else 0.0
            H_obs = s("obs", "anchorage", "hours") + s("obs", "offshore_hold", "hours")
            H_exp = s("exp", "anchorage", "hours") + s("exp", "offshore_hold", "hours")
            fuel_wait_obs = sum(s("obs", t, m) for t in ["anchorage", "offshore_hold"] for m in ["ae_fuel_t", "boiler_fuel_t", "me_fuel_t"])
            fuel_wait_exp = sum(s("exp", t, m) for t in ["anchorage", "offshore_hold"] for m in ["ae_fuel_t", "boiler_fuel_t", "me_fuel_t"])
            he = d[f"exp:{v}|offshore|hours"].loc[a:b].sum() if f"exp:{v}|offshore|hours" in d else 0
            fm = d[f"exp:{v}|offshore|me_fuel_t"].loc[a:b].sum() / he if he > 0 else np.nan
            rows.append(dict(SID=sid, port=port, window=w, vclass=v, net_excess_wait_h=H_obs - H_exp,
                             wait_h_obs=H_obs, wait_h_exp=H_exp, net_excess_wait_fuel_t=fuel_wait_obs - fuel_wait_exp,
                             f_main_t_per_h=fm))
J = pd.DataFrame(rows).merge(P[["SID", "storm", "season", "port", "intensity"]], on=["SID", "port"])
med = J.groupby("vclass").f_main_t_per_h.median()
J["f_main_t_per_h"] = J.f_main_t_per_h.fillna(J.vclass.map(med))
if MODEL == "revised":
    J = arrival.add_inputs(J)
J["central_me_fuel_saved_t"], J["central_ae_fuel_added_t"], J["central_boiler_fuel_added_t"] = arrival.event_fuel(J, 72, 24, SPEED_FLOOR, MODEL)
J.to_csv(os.path.join(OUT, "jit_pairs.csv"), index=False)


def save_per_hour(T, W):
    r = max(T / (T + W), SPEED_FLOOR)
    return T * (1 - r ** 2) / W


def revised_rows(d, w, g, idx):
    """scenario rows of the revised model for one group; idx: the bootstrap draws of cyclones"""
    G = d.groupby("SID")[["net_excess_wait_h", "net_excess_wait_fuel_t"]].sum()
    Bh, Bf = G.net_excess_wait_h.to_numpy()[idx].sum(axis=1), G.net_excess_wait_fuel_t.to_numpy()[idx].sum(axis=1)
    H_lo, H_hi = np.percentile(Bh, [2.5, 97.5])
    X_lo, X_hi = np.percentile(Bf, [2.5, 97.5])
    out = []
    for T in [24, 72, 120]:
        for W in [12, 24, 48, "upper"]:
            me, ae, bo = arrival.event_fuel(d, T, W, SPEED_FLOOR, MODEL)
            x = pd.DataFrame({"SID": d.SID.to_numpy(), "me": me, "ae": ae, "bo": bo}).groupby("SID")[["me", "ae", "bo"]].sum()
            net = (x.me - x.ae - x.bo).to_numpy()
            fuel = max(0.0, net.sum())
            lo, hi = np.maximum(0, np.percentile(net[idx].sum(axis=1), [2.5, 97.5]))
            for price in [450, 650, 900]:
                out.append(dict(window=w, intensity=g, n_pairs=d[["SID", "port"]].drop_duplicates().shape[0], model=MODEL,
                                speed_floor=SPEED_FLOOR, net_excess_wait_h=max(0.0, G.net_excess_wait_h.sum()),
                                wait_h_lo=H_lo, wait_h_hi=H_hi, excess_waiting_fuel_t=G.net_excess_wait_fuel_t.sum(),
                                excess_waiting_fuel_lo=X_lo, excess_waiting_fuel_hi=X_hi, T_h=T, W_h=W,
                                main_engine_fuel_saved_t=x.me.sum(), generator_fuel_added_t=x.ae.sum(),
                                boiler_fuel_added_t=x.bo.sum(), fuel_saved_t=fuel, co2_saved_t=fuel * CF,
                                co2_lo=lo * CF, co2_hi=hi * CF, fuel_price=price, fuel_cost_saved_usd=fuel * price,
                                scc51_usd=fuel * CF * 51, scc190_usd=fuel * CF * 190))
    return out


sc = []
rng = np.random.default_rng(1)
groups = list(J.groupby(["window", "intensity"])) + [((w, "All storms"), J[J.window == w]) for w in WIN]
for (w, g), d in groups:
    if MODEL == "revised":
        nS = d.SID.nunique()
        sc += revised_rows(d, w, g, rng.integers(0, nS, size=(1000, nS)))
        continue
    d = d.assign(fh=d.net_excess_wait_h * d.f_main_t_per_h)      # t main fuel "at stake" per unit per_h
    G = d.groupby("SID")[["net_excess_wait_h", "fh", "net_excess_wait_fuel_t"]].sum()
    B = G.values[rng.integers(0, len(G), size=(1000, len(G)))].sum(axis=1)
    H, FH = max(0.0, G.net_excess_wait_h.sum()), max(0.0, G.fh.sum())
    FH_lo, FH_hi = np.maximum(0, np.percentile(B[:, 1], [2.5, 97.5]))
    H_lo, H_hi = np.percentile(B[:, 0], [2.5, 97.5])
    for T in [24, 72, 120]:
        for W in [12, 24, 48, "upper"]:
            per_h = 2.0 if W == "upper" else save_per_hour(T, W)
            fuel, lo, hi = FH * per_h, FH_lo * per_h, FH_hi * per_h
            for price in [450, 650, 900]:
                sc.append(dict(window=w, intensity=g, n_pairs=d[["SID", "port"]].drop_duplicates().shape[0],
                               net_excess_wait_h=H, wait_h_lo=H_lo, wait_h_hi=H_hi,
                               relocated_hotel_fuel_t=max(0.0, G.net_excess_wait_fuel_t.sum()),
                               T_h=T, W_h=W, fuel_saved_t=fuel, co2_saved_t=fuel * CF, co2_lo=lo * CF, co2_hi=hi * CF,
                               fuel_price=price, fuel_cost_saved_usd=fuel * price,
                               scc51_usd=fuel * CF * 51, scc190_usd=fuel * CF * 190))
S = pd.DataFrame(sc)
S.to_csv(os.path.join(OUT, "jit_scenarios.csv"), index=False)
pd.set_option("display.width", 200)
base = S[(S.T_h == 72) & (S.fuel_price == 650)]
print(base.pivot_table(index=["window", "intensity"], columns="W_h", values="co2_saved_t", aggfunc="first").round(0).to_string())
cols = ["window", "intensity", "n_pairs", "net_excess_wait_h", "wait_h_lo", "wait_h_hi"] + (
    ["relocated_hotel_fuel_t"] if MODEL == "v1.0.0" else
    ["excess_waiting_fuel_t", "main_engine_fuel_saved_t", "generator_fuel_added_t", "boiler_fuel_added_t"]) + [
    "co2_saved_t", "co2_lo", "co2_hi", "fuel_cost_saved_usd"]
print(f"arrival model: {MODEL}")
print(base[base.W_h.astype(str) == "24"][cols].round(0).to_string(index=False))
