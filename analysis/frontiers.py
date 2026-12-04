"""Shared code of the revision analyses (frontiers_*.py, outputs in revision_frontiers/).
Panel runs are cached as window sums in HURR_OUT/frontiers/; FRONTIERS sets the output folder.
Window sums use the all-ship series of each zone, as Table S2 does, so the class reconciliation of step 02 does not
enter. Intervals: 1,000 draws resampling cyclones; permutation: 2,000 draws of one placebo year per event.
"""
import os, warnings
import numpy as np, pandas as pd
import panel
from panel import OUT, TIERS

FRONT = os.environ.get("FRONTIERS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "revision_frontiers"))
CACHE = os.path.join(OUT, "frontiers")
os.makedirs(CACHE, exist_ok=True)
INTS = panel.INT_LABELS
CLASSES = INTS + ["All"]
ZONES = TIERS + ["total"]
WAIT = ["anchorage", "offshore_hold"]
ZONES_W = ZONES + ["waiting"]
MEAS = {"hours": "hours", "co2_t": "co2"}
SERIES = sorted({f"all|{z}|{m}" for z in ZONES for m in MEAS})
HEAD = [("Total CO2, storm window", "all", "total", "co2_t", "storm"),
        ("Total CO2, after window", "all", "total", "co2_t", "after"),
        ("Total vessel-hours, storm window", "all", "total", "hours", "storm"),
        ("Berth CO2, storm window", "all", "port", "co2_t", "storm"),
        ("Anchorage vessel-hours, after window", "all", "anchorage", "hours", "after"),
        ("Offshore-hold vessel-hours, after window", "all", "offshore_hold", "hours", "after"),
        ("Open-water vessel-hours, storm window", "all", "offshore", "hours", "storm"),
        ("Port calls, storm window", "all", "port", "port_calls", "storm")]
HEAD_COLS = sorted({f"{v}|{t}|{m}" for _, v, t, m, _ in HEAD})
LIMITS = {"prep": lambda k: (np.full_like(k, -2), np.full_like(k, -1)), "storm": lambda k: (np.zeros_like(k), k - 1),
          "after": lambda k: (k, k + 9), "event30": lambda k: (np.full_like(k, -2), k + 29)}
KEYS = ["SID", "port", "placebo_year"]


def out_dir(task):
    d = os.path.join(FRONT, task)
    os.makedirs(d, exist_ok=True)
    return d


def window_sums(Dd):
    """daily frame of panel.run -> one row per pair-year x window x zone (+ waiting = anchorage + offshore hold)
    with observed and expected ship-hours and CO2 of the all-ship series."""
    Dd = Dd.copy()
    Dd["placebo_year"] = Dd.placebo_year.fillna(0).astype(int)
    k, r = Dd.k_days.to_numpy().astype(int), Dd.rel_day.to_numpy().astype(int)
    cols = [c for c in Dd.columns if c.startswith(("obs:all|", "exp:all|"))]
    out = []
    for w, f in LIMITS.items():
        lo, hi = f(k)
        g = Dd[(r >= lo) & (r <= hi)].groupby(KEYS)[cols].sum(min_count=0)
        for z in ZONES_W:
            zz = WAIT if z == "waiting" else [z]
            x = pd.DataFrame(index=g.index)
            for kind in ("obs", "exp"):
                for m, short in MEAS.items():
                    cc = [f"{kind}:all|{t}|{m}" for t in zz if f"{kind}:all|{t}|{m}" in g]
                    x[f"{kind}_{short}"] = g[cc].sum(axis=1) if cc else 0.0
            out.append(x.assign(window=w, zone=z).reset_index())
    return pd.concat(out, ignore_index=True)


def cached_run(name, opts=None, placebo=False, D=None, cache=True):
    """panel.run with the head series and the all-ship zone series; returns (head results, window sums), cached
    unless cache=False."""
    fr, fw = os.path.join(CACHE, f"{name}_head.csv.gz"), os.path.join(CACHE, f"{name}_windows.csv.gz")
    if cache and os.path.exists(fr) and os.path.exists(fw):
        return pd.read_csv(fr), pd.read_csv(fw)
    D = D or panel.load()
    R, Dd = panel.run(D, opts=opts, cols=sorted(set(HEAD_COLS) | set(SERIES)), daily_cols=set(SERIES), placebo=placebo)
    R = R[(R.vclass.astype(str) + "|" + R.tier.astype(str) + "|" + R.measure.astype(str)).isin(HEAD_COLS)]
    W = window_sums(Dd)
    meta = R[["SID", "port", "season", "intensity"]].drop_duplicates(["SID", "port"])
    W = W.merge(meta, on=["SID", "port"], how="left")
    if cache:
        R.to_csv(fr, index=False); W.to_csv(fw, index=False)
    return R, W


def pairs_n(d):
    return d[[c for c in KEYS if c in d]].drop_duplicates().shape[0]


# ------------------------------------------------------------------ other daily series (B tasks)
TABLES = os.environ.get("FRONTIER_TABLES", os.path.join(panel.ROOT, "frontiers"))
GULF_FL = ["Tampa", "Manatee", "Panama City"]


def table(name, **kw):
    """a table of `python -m portstorm revision` (pipeline step 13) in HURR_DATA/frontiers"""
    p = os.path.join(TABLES, f"frontier_{name}.csv.gz")
    return pd.read_csv(p if os.path.exists(p) else p[:-3], **kw)


def is_gulf(port):
    s = port.replace(", Port of", "").split(",")[-1].strip()[:2]
    return s in ("TX", "LA", "MS", "AL") or (s == "FL" and any(g in port for g in GULF_FL))


def default_pairs():
    W = cached_run("default")[1]
    return W[["SID", "port", "season", "intensity"]].drop_duplicates(["SID", "port"])


def series_run(name, z, measures, D=None, placebo=False):
    """panel.run on other daily series, for the 339 events of the paper (the 50 t/day screen is not applied again).
    z: date, complex, tier, vclass and the measures, one row per day x complex x tier x vclass; tier and vclass may
    carry other categories (they are summed to 'total' and 'all' as zones and classes are). Returns window sums,
    one row per pair-year x window x series (vclass|tier|measure) with obs and exp; cached."""
    f = os.path.join(CACHE, f"{name}_series.csv.gz")
    if os.path.exists(f):
        return pd.read_csv(f)
    D = D or panel.load()
    ev = default_pairs()
    z = z[z.complex.isin(ev.port.unique())].copy()
    z["date"] = pd.to_datetime(z.date)
    if "co2_t" not in z:
        z["co2_t"] = 0.0
    meas = list(dict.fromkeys(list(measures) + ["co2_t"]))
    for c in ("complex", "tier", "vclass"):
        z[c] = z[c].astype("category")
    cols = sorted({f"{v}|{t}|{m}" for v in list(z.vclass.cat.categories) + ["all"]
                   for t in list(z.tier.cat.categories) + ["total"] for m in meas})
    old, panel.MEAS = panel.MEAS, meas
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)      # all-NaN slices of series that are zero in a year
            _, Dd = panel.run(dict(D, z=z), opts=dict(min_co2=0), cols=cols, daily_cols=set(cols), placebo=placebo)
    finally:
        panel.MEAS = old
    Dd = Dd.merge(ev[["SID", "port"]], on=["SID", "port"])
    Dd["placebo_year"] = Dd.placebo_year.fillna(0).astype(int)
    k, r = Dd.k_days.to_numpy().astype(int), Dd.rel_day.to_numpy().astype(int)
    S = [c[4:] for c in Dd.columns if c.startswith("obs:")]
    out = []
    for w, fn in LIMITS.items():
        lo, hi = fn(k)
        g = Dd[(r >= lo) & (r <= hi)].groupby(KEYS)[[f"obs:{s}" for s in S] + [f"exp:{s}" for s in S]].sum()
        O, E = g[[f"obs:{s}" for s in S]].to_numpy(), g[[f"exp:{s}" for s in S]].to_numpy()
        idx = g.index.to_frame(index=False).loc[np.repeat(np.arange(len(g)), len(S))].reset_index(drop=True)
        out.append(idx.assign(window=w, series=np.tile(S, len(g)), obs=O.ravel(), exp=E.ravel()))
    L = pd.concat(out, ignore_index=True)
    L[["vclass", "zone", "measure"]] = L.series.str.split("|", expand=True)
    L = L.drop(columns="series").merge(ev, on=["SID", "port"], how="left")
    L.to_csv(f, index=False)
    return L


def pooled_series(L, by=("vclass", "zone", "measure"), windows=tuple(LIMITS), n=1000, seed=1, classes=CLASSES):
    """pooled ratio of sums per cyclone class x window x series, 95% intervals from resampling cyclones (the draws
    of pooled_table); delta = observed - expected."""
    by = list(by)
    rows = []
    for cls in classes:
        d = L if cls == "All" else L[L.intensity == cls]
        d = d[d.window.isin(windows)]
        if d.empty:
            continue
        o = d.pivot_table(index="SID", columns=["window"] + by, values="obs", aggfunc="sum", fill_value=0.0)
        e = d.pivot_table(index="SID", columns=["window"] + by, values="exp", aggfunc="sum", fill_value=0.0).reindex_like(o)
        rng = np.random.default_rng(seed)
        draw = rng.integers(0, len(o), size=(n, len(o)))
        C = np.zeros((n, len(o)))
        np.add.at(C, (np.arange(n)[:, None], draw), 1.0)
        BO, BE = C @ o.to_numpy(), C @ e.to_numpy()
        with np.errstate(all="ignore"):
            lo, hi = np.nanpercentile(BO / BE, [2.5, 97.5], axis=0)
        to, te = o.to_numpy().sum(axis=0), e.to_numpy().sum(axis=0)
        npairs = pairs_n(d)
        for j, key in enumerate(o.columns):
            ok = te[j] > 0
            rows.append(dict(cyclone_class=cls, **dict(zip(["window"] + by, key)), n_events=npairs, observed=to[j],
                             expected=te[j], delta=to[j] - te[j], ratio=to[j] / te[j] if ok else np.nan,
                             lo=lo[j] if ok else np.nan, hi=hi[j] if ok else np.nan))
    return pd.DataFrame(rows)


def pooled_table(W, n=1000, seed=1, zones=ZONES_W, windows=tuple(LIMITS), label=None):
    """Table S2 layout: cyclone class x window x zone x measure, ratio of sums with 95% intervals from resampling
    cyclones. zone_share = zone's share of expected study-region CO2 over prep + storm + after (as in Table S2)."""
    rows = []
    for cls in CLASSES:
        d = W if cls == "All" else W[W.intensity == cls]
        d = d[d.zone.isin(zones) & d.window.isin(windows)]
        if d.empty:
            continue
        v = ["obs_hours", "exp_hours", "obs_co2", "exp_co2"]
        piv = d.pivot_table(index="SID", columns=["window", "zone"], values=v, aggfunc="sum", fill_value=0.0)
        M = piv.to_numpy()
        rng = np.random.default_rng(seed)
        B = M[rng.integers(0, len(M), size=(n, len(M)))].sum(axis=1)
        tot = M.sum(axis=0)
        ix = {c: i for i, c in enumerate(piv.columns)}
        sh = d[d.window.isin(["prep", "storm", "after"]) & d.zone.isin(TIERS)].groupby("zone").exp_co2.sum()
        sh = sh / sh.sum()
        npairs = pairs_n(d)
        for w in windows:
            for z in zones:
                for m in ("hours", "co2"):
                    io, ie = ix.get((f"obs_{m}", w, z)), ix.get((f"exp_{m}", w, z))
                    if io is None or tot[ie] <= 0:
                        continue
                    with np.errstate(all="ignore"):
                        lo, hi = np.nanpercentile(B[:, io] / B[:, ie], [2.5, 97.5])
                    share = 1.0 if z == "total" else (sh[WAIT].sum() if z == "waiting" else sh.get(z, np.nan))
                    rows.append(dict(cyclone_class=cls, window=w, zone=z, measure=m, n_events=npairs, observed=tot[io],
                                     expected=tot[ie], ratio=tot[io] / tot[ie], lo=lo, hi=hi, zone_share_of_baseline_co2=share))
    T = pd.DataFrame(rows)
    if label is not None:
        T.insert(0, "run", label)
    return T


def normals_rows(R, variant):
    """rows in the layout of robust_normals.csv (06_robustness.py, part c)."""
    out = []
    for key in HEAD:
        _, v, t, m, ph = key
        for g in INTS:
            d = R[(R.vclass == v) & (R.tier == t) & (R.measure == m) & (R.phase == ph) & (R.intensity == g)]
            if len(d) < 5:
                continue
            lo, hi = panel.boot_ratio(d, "obs", "expected")
            out.append(dict(variant=variant, outcome=key[0], intensity=g, n=len(d), ratio=d.obs.sum() / d.expected.sum(), lo=lo, hi=hi))
    return pd.DataFrame(out)


def class_counts(W, label):
    d = W[["SID", "port", "intensity"]].drop_duplicates(["SID", "port"])
    c = d.intensity.value_counts().reindex(INTS).fillna(0).astype(int)
    return pd.DataFrame([dict(run=label, **{k: int(c[k]) for k in INTS}, total=int(c.sum()))])


def bh(p):
    """Benjamini-Hochberg adjusted p-values (NaN kept)."""
    p = np.asarray(p, float); q = np.full_like(p, np.nan); ok = np.isfinite(p)
    x = p[ok]; o = np.argsort(x); m = len(x)
    adj = np.minimum.accumulate((x[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    q_ok = np.empty(m); q_ok[o] = np.minimum(adj, 1.0); q[ok] = q_ok
    return q


def permutation(W, PL, n=2000, seed=7, zones=ZONES_W, windows=tuple(LIMITS)):
    """observed pooled ratio against n placebo draws (one placebo year per event) for every class x window x zone x
    measure; p = (#|ln draw| >= |ln observed| + 1) / (n + 1), as in 06_robustness.py."""
    rows = []
    rng = np.random.default_rng(seed)
    v = ["obs_hours", "exp_hours", "obs_co2", "exp_co2"]
    for cls in CLASSES:
        d = W if cls == "All" else W[W.intensity == cls]
        p = PL if cls == "All" else PL[PL.intensity == cls]
        d, p = d[d.zone.isin(zones) & d.window.isin(windows)], p[p.zone.isin(zones) & p.window.isin(windows)]
        real = d.pivot_table(index=["SID", "port"], columns=["window", "zone"], values=v, aggfunc="sum", fill_value=0.0)
        pm = p.pivot_table(index=["SID", "port", "placebo_year"], columns=["window", "zone"], values=v, aggfunc="sum",
                           fill_value=0.0).reindex(columns=real.columns, fill_value=0.0)
        if len(pm) == 0:
            continue
        pm = pm.sort_index()
        pair = pm.index.droplevel("placebo_year")
        starts = np.flatnonzero(np.r_[True, pair[1:] != pair[:-1]])
        sizes = np.diff(np.r_[starts, len(pm)])
        X = pm.to_numpy()
        S = np.empty((n, X.shape[1]))
        for c0 in range(0, n, 100):
            c1 = min(n, c0 + 100)
            pick = starts + np.floor(rng.random((c1 - c0, len(starts))) * sizes).astype(int)
            S[c0:c1] = X[pick].sum(axis=1)
        tot = real.to_numpy().sum(axis=0)
        ix = {c: i for i, c in enumerate(real.columns)}
        for w in windows:
            for z in zones:
                for m in ("hours", "co2"):
                    io, ie = ix.get((f"obs_{m}", w, z)), ix.get((f"exp_{m}", w, z))
                    if io is None or tot[ie] <= 0:
                        continue
                    rr = tot[io] / tot[ie]
                    with np.errstate(all="ignore"):
                        dr = S[:, io] / S[:, ie]
                    dr = dr[np.isfinite(dr) & (dr > 0)]
                    if len(dr) < n or not rr > 0:
                        pv = np.nan
                    else:
                        pv = (np.sum(np.abs(np.log(dr)) >= abs(np.log(rr))) + 1) / (n + 1)
                    rows.append(dict(cyclone_class=cls, window=w, zone=z, measure=m, n_events=len(real), n_events_with_placebo=len(starts),
                                     ratio=rr, null_median=np.median(dr) if len(dr) else np.nan,
                                     null_2_5=np.percentile(dr, 2.5) if len(dr) else np.nan,
                                     null_97_5=np.percentile(dr, 97.5) if len(dr) else np.nan, p_perm=pv))
    T = pd.DataFrame(rows)
    T["q_bh_all_rows"] = bh(T.p_perm)
    return T
