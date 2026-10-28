"""Vessel-time the fuel model leaves unobserved, per port and day.

The fuel model credits each message with the time to the ship's next message when the gap is an
ordinary reporting interval or can be filled (up to 72 h for a ship that stays put, 6 h for a
moving one); a longer gap is unobserved and carries no fuel. discard_share = unobserved /
(credited + unobserved), with unobserved time counted up to 24 h per gap; test it with
`portstorm window` to see whether storms leave more time unobserved.

    python -m portstorm gaps --src fuel/ --ports ports.geojson --out port_daily_gaps.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .parallel import imap
from .ports import assign_ports
from .zones import FUEL_FILES, _geometry

SPAN_CAP_HOURS = 24.0


def day_gaps(task: tuple) -> tuple:
    path, ports_path = task
    tag = Path(path).stem.rsplit("_", 1)[-1]
    df = pd.read_parquet(path, columns=["imo", "base_date_time", "longitude",
                                        "latitude", "interval_h", "unobserved_h"])
    if df.empty:
        return tag, pd.DataFrame()

    polys, idx = _geometry(ports_path)
    df["port"] = assign_ports(df["longitude"].to_numpy(), df["latitude"].to_numpy(),
                              polys, idx)
    df = df[df["port"] != ""]
    if df.empty:
        return tag, pd.DataFrame()

    df["discarded_h"] = df["unobserved_h"].clip(upper=SPAN_CAP_HOURS)
    df["date"] = pd.to_datetime(df["base_date_time"]).dt.date

    out = (df.groupby(["date", "port"], as_index=False)
             .agg(n_messages=("interval_h", "size"),
                  n_vessels=("imo", "nunique"),
                  hours_credited=("interval_h", "sum"),
                  hours_discarded=("discarded_h", "sum"),
                  n_gaps_over=("unobserved_h", lambda s: int((s > 0).sum()))))
    return tag, out


def main() -> int:
    p = argparse.ArgumentParser(description="Vessel-time the fuel model leaves unobserved")
    p.add_argument("--src", type=Path, required=True, help="directory of fuel parquets")
    p.add_argument("--ports", type=Path, required=True, help="USACE Principal Ports GeoJSON")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start", default=None, help="first day (YYYY-MM-DD)")
    p.add_argument("--end", default=None, help="last day (YYYY-MM-DD)")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    files = [f for f in sorted(args.src.glob(FUEL_FILES))
             if (args.start is None or f.stem[-10:] >= args.start)
             and (args.end is None or f.stem[-10:] <= args.end)]
    if not files:
        raise SystemExit(f"no fuel parquet under {args.src}")
    frames = [out for _, out in imap(day_gaps, [(str(f), str(args.ports)) for f in files],
                                     args.workers) if not out.empty]
    if not frames:
        raise SystemExit("no port-day produced any rows")
    panel = pd.concat(frames, ignore_index=True).sort_values(["port", "date"])
    total = panel["hours_credited"] + panel["hours_discarded"]
    panel["discard_share"] = np.where(total > 0, panel["hours_discarded"] / total, 0.0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(args.out, index=False)
    share = panel["hours_discarded"].sum() / total.sum()
    print(f"{len(panel):,} port-days, {share:.2%} of vessel-time unobserved -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
