"""Ship registry from an S&P Global vessel export: year of build and scrubber technology.

The fuel model takes the year of build from it (`portstorm fuel --registry`), and `portstorm
zones --fleet` the scrubber technology. S&P carries no build year: it is taken from the status
date of in-service ships and otherwise imputed from the ship's IMO-number block (built_source says
which). With a Clarksons scrubber register, the scrubber technology is added and --install-dates
writes each scrubber's install date (`portstorm fuel --scrubber`, `portstorm zones --scrubber-dates`).

    python -m portstorm fleet --sp sp_export.csv --scrubber scrubber_fleet.xlsx \
        --out fleet_registry.csv --install-dates scrubber_install_dates.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .sulfur import load_scrubber_install


def main() -> int:
    p = argparse.ArgumentParser(description="Ship registry (year of build, scrubber technology) from S&P")
    p.add_argument("--sp", type=Path, required=True, help="S&P Global full export CSV")
    p.add_argument("--scrubber", type=Path, default=None, help="Clarksons scrubber register")
    p.add_argument("--sheet", default="Listing (2)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--install-dates", type=Path, default=None,
                   help="also write imo,install_date from the scrubber register")
    p.add_argument("--imo-list", type=Path, default=None,
                   help="one-column file of IMO numbers to restrict to")
    args = p.parse_args()

    sp = pd.read_csv(args.sp, low_memory=False)
    sp["imo"] = pd.to_numeric(sp["IMO_Number"], errors="coerce")
    sp = sp.dropna(subset=["imo"])
    sp["imo"] = sp["imo"].astype("int64")
    if args.imo_list:
        wanted = pd.to_numeric(pd.read_csv(args.imo_list).iloc[:, 0], errors="coerce")
        sp = sp[sp["imo"].isin(set(wanted.dropna().astype("int64")))]

    eff = pd.to_datetime(sp["Ship_Status_Effective_Date"], errors="coerce", format="mixed")
    dwt = pd.to_numeric(sp["DWT"], errors="coerce")
    delivered = sp["Ship_Status"].astype(str).str.strip().eq("In Service/Commission")
    built = eff.dt.year.where(delivered)
    fit = pd.DataFrame({"imo": sp["imo"], "yr": built})
    fit = fit[fit["yr"].between(1900, 2030)]
    edges = np.arange(1_000_000, 10_100_000, 100_000)
    lut = fit.groupby(pd.cut(fit["imo"], edges), observed=True)["yr"].median()
    imputed = pd.cut(sp["imo"], edges).map(lut)
    source = np.where(built.notna(), "status_date",
                      np.where(imputed.notna(), "imo_segment", "none"))
    year = built.fillna(imputed)

    out = pd.DataFrame({
        "IMO Number": sp["imo"].to_numpy(),
        "Dwt": dwt.to_numpy(),
        "Built Date": pd.to_datetime(
            year.astype("Float64").astype("float").round(),
            format="%Y", errors="coerce").dt.strftime("01-Jul-%Y").to_numpy(),
        "built_source": source,
        "SOx Scrubber Technology Type": "No Scrubber",
    })

    if args.scrubber:
        if args.scrubber.suffix.lower() in (".xlsx", ".xls"):
            sc = pd.read_excel(args.scrubber, sheet_name=args.sheet)
        else:
            sc = pd.read_csv(args.scrubber, encoding="latin-1")
        sc["imo"] = pd.to_numeric(sc["IMO Number"], errors="coerce")
        sc = sc.dropna(subset=["imo"]).drop_duplicates(subset=["imo"], keep="first")
        tech = sc.set_index(sc["imo"].astype("int64"))["SOx Scrubber Technology Type"]
        out["SOx Scrubber Technology Type"] = out["IMO Number"].map(tech).fillna("No Scrubber")
        if args.install_dates:
            dates = load_scrubber_install(args.scrubber, args.sheet)
            args.install_dates.parent.mkdir(parents=True, exist_ok=True)
            dates.to_csv(args.install_dates, index=False)
            print(f"{len(dates):,} install dates -> {args.install_dates}")

    out = out[~(out["Dwt"].isna() | (out["Dwt"] <= 0) | out["Built Date"].isna())]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"{len(out):,} ships -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
