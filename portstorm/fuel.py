"""GHG4 fuel and CO2 for every AIS message (ghg4_fuel.py), one set of files per day.

    python -m portstorm fuel --src ais/ --out fuel/ --sp sp_global_export.csv \
        --scrubber scrubber_install_dates.csv --registry fleet_registry.csv --zones tier_map.parquet \
        --start 2021-01-01 --end 2021-12-31 --workers 8

Writes ghg4_fuel_msg_<date>.parquet (one row per message), ghg4_fuel_ship_day_<date>.csv and
ghg4_fuel_day_<date>.csv. The days are split into contiguous blocks, one per worker; a worker runs
its days in order and hands each day's first messages to the day before as its look-ahead, so
each AIS file is read once (plus one day at each block edge). A day whose files exist is skipped.
The output folder keeps a stamp of the code and inputs, and a rerun with different ones stops
instead of mixing days (--force recomputes every day).
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from . import ghg4_fuel as F
from .ais import find_day, list_days, read_polars

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
AIS_COLS = ["MMSI", "BaseDateTime", "LAT", "LON", "SOG", "IMO", "Draft"]


def read_day(src: str, date: str):
    path = find_day(Path(src), date)
    if path is None:
        return None
    df = read_polars(path)
    return F.normalise(df.select([c for c in AIS_COLS if c in df.columns]).to_pandas())


def next_date(d: str) -> str:
    return (pd.Timestamp(d) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")


def run_block(args):
    dates, cfg = args
    static = F.ship_table(cfg["sp"], scrubber_file=cfg["scrubber"], registry_file=cfg["registry"],
                          keep_dwt0=cfg["keep_dwt0"])
    zmap = F.load_zone_map(cfg["zones"]) if cfg["zones"] else None
    light = F.load_lightering(cfg["lightering"]) if cfg["lightering"] else None
    out, done, cache = Path(cfg["out"]), [], None
    for i, d in enumerate(dates):

        files = [out / F.FILES[k].format(date=d) for k in ("msg", "day")]
        if all(f.exists() and f.stat().st_size > 0 for f in files) and not cfg["force"]:
            done.append((d, "cached", 0.0))
            cache = None
            continue
        t0 = time.time()
        try:
            ais = cache[1] if cache and cache[0] == d else read_day(cfg["src"], d)
            if ais is None:
                raise FileNotFoundError(f"no AIS file for {d}")
            nd = next_date(d)
            nxt = read_day(cfg["src"], nd)
            df = F.process_day(ais, static, lookahead=None if nxt is None else F.first_messages(nxt),
                               ports_file=cfg["ports"], coast_file=cfg["coast"], zone_map=zmap,
                               lightering=light, low_load=cfg["low_load"])
            s = F.write_outputs(df, out, d).iloc[0]
            cache = (nd, nxt) if i + 1 < len(dates) and dates[i + 1] == nd else None
            done.append((d, "ok", time.time() - t0))
            print(f"  {d}  {time.time() - t0:5.0f} s  {int(s.messages):>9,} msgs  {int(s.ships):>6,} ships"
                  f"  {s.fuel_t:10,.1f} t fuel", flush=True)
        except Exception as exc:
            done.append((d, f"FAILED: {type(exc).__name__}: {exc}", time.time() - t0))
            cache = None
            print(f"  {d}  FAILED: {type(exc).__name__}: {exc}", flush=True)
    return done


def stamp(cfg: dict) -> str:
    h = hashlib.md5()
    for f in ("ghg4_fuel.py", "ghg4_tables.py"):
        h.update((HERE / f).read_bytes())
    h.update(f"low_load={cfg['low_load']} keep_dwt0={cfg['keep_dwt0']}".encode())
    for k in ("sp", "scrubber", "registry", "zones", "ports", "coast", "lightering"):
        p = cfg[k]
        h.update(f"{k}={Path(p).name}:{Path(p).stat().st_size}".encode() if p else f"{k}=".encode())
    return h.hexdigest()[:16]


def main() -> int:
    p = argparse.ArgumentParser(description="GHG4 fuel per AIS message, one set of files per day")
    p.add_argument("--src", type=Path, required=True, help="daily AIS files, flat or in year folders")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sp", type=Path, required=True,
                   help="S&P Global ship file (IMO_Number, Stat_Code_5, DWT, GT, Draught)")
    p.add_argument("--scrubber", type=Path, help="scrubber listing, or a csv of imo, install_date")
    p.add_argument("--registry", type=Path, help="registry with IMO Number and Built Date")
    p.add_argument("--zones", type=Path, help="tier map from `portstorm tiers` (berth versus anchored)")
    p.add_argument("--ports", type=Path, default=DATA / "ports.csv")
    p.add_argument("--coast", type=Path, default=DATA / "coast_points.csv")
    p.add_argument("--lightering", type=Path, default=DATA / "lightering_areas.geojson")
    p.add_argument("--low-load", choices=["epa", "ghg4"], default="epa",
                   help="epa: main engine at no less than 2%% load when moving; ghg4: no fuel below 7%% MCR")
    p.add_argument("--keep-dwt0", action="store_true", help="keep ships with DWT 0 (small craft)")
    p.add_argument("--start", default=None)
    p.add_argument("--end", default=None)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--force", action="store_true", help="recompute days that already have output")
    a = p.parse_args()
    cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
    for k in ("sp", "scrubber", "registry", "zones", "ports", "coast", "lightering"):
        if cfg[k] and not Path(cfg[k]).is_file():
            p.error(f"--{k} not found: {cfg[k]}")
    dates = [d for d in list_days(a.src)
             if (a.start is None or d >= a.start) and (a.end is None or d <= a.end)]
    if not dates:
        p.error(f"no AIS days in {a.src}")
    a.out.mkdir(parents=True, exist_ok=True)
    st, sf = stamp(cfg), a.out / ".stamp"
    have = list(a.out.glob(F.FILES["msg"].format(date="*")))
    if have and sf.exists() and sf.read_text() != st and not a.force:
        sys.exit(f"ERROR: {a.out} holds {len(have)} days made with other code or inputs "
                 f"(stamp {sf.read_text()} vs {st}). Move them away or rerun with --force.")
    sf.write_text(st)
    print(f"days {dates[0]} .. {dates[-1]} ({len(dates)}) | workers {a.workers} | out {a.out} | stamp {st}",
          flush=True)
    blocks = [[str(d) for d in b] for b in np.array_split(np.array(dates), min(a.workers, len(dates))) if len(b)]
    t0, res = time.time(), []
    with ProcessPoolExecutor(max_workers=len(blocks)) as pool:
        for fut in as_completed([pool.submit(run_block, (b, cfg)) for b in blocks]):
            res += fut.result()
    bad = [r for r in res if r[1].startswith("FAILED")]
    print(f"done in {(time.time() - t0) / 60:.1f} min | ok {sum(r[1] == 'ok' for r in res)} | "
          f"cached {sum(r[1] == 'cached' for r in res)} | failed {len(bad)}")
    for d, s, _ in sorted(bad):
        print(f"  {d}  {s}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
