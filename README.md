# portstorm

Hurricane impacts on U.S. port traffic, fuel, CO2 and SO2, measured from AIS vessel positions.

`portstorm` counts daily port calls the way [CyPort](https://github.com/ChenchenMobility/Maritime-Data-CyPort)
does, estimates fuel, CO2 and SO2 for every AIS message with the IMO Fourth GHG Study (GHG4)
bottom-up method, and measures what each tropical cyclone did to them: CyPort's disruption and
recovery metrics, and the elasticity of emissions to traffic during storms. `analysis/` turns
those tables into the paper's figures and tables.

```
portstorm/          the pipeline, python -m portstorm <command>
analysis/           the analysis: storm panel, figures, tables
results/pipeline/   every table the pipeline produced for 2015-2023
results/figures/ tables/ source_data/ numbers/     what analysis/ produced from them
revision_frontiers/ the revision analyses (analysis/frontiers_*.py), one folder per task, with a README
run_analysis.sh     results/pipeline -> results/
run_mock.sh         synthetic data -> pipeline -> analysis
run_pipeline.sh     the full pipeline on an input folder (used by run_mock.sh and the real run)
```

## Install

```bash
pip install -e .                            # the pipeline; add .[prophet] for the Prophet baseline,
                                            # .[weather] for the ERA5 download (step 12)
pip install -r analysis/requirements.txt    # the analysis: matplotlib, statsmodels, scipy, basemap, openpyxl
```

Python 3.10 or later. The scripts are bash; on Windows run them from WSL or Git Bash.

## Two one-command runs

**Analysis from the tables in this repository** (about 20 minutes):

```bash
bash run_analysis.sh
```

This unpacks `results/pipeline/` into `data/processed/` (1 GB, about 10 seconds), runs the 20
steps of `analysis/`, and writes the figures, tables and source data to `results/`. Intermediate
tables and one log per step go to `data/analysis/`. The last step, `check_reproduction.py`,
checks the sample and headline numbers against the paper and prints `REPRODUCED`.

**Everything from scratch on synthetic data** (about 20 minutes):

```bash
bash run_mock.sh            # or: bash run_mock.sh <folder>, default demo/
```

This generates eleven ports at real Gulf and Atlantic locations, thirteen fake 2021 storms, four
years (2018-2021) of fake AIS and fake ERA5 wind around the storms, then runs every pipeline stage (`run_pipeline.sh`) and the whole
analysis on them. The numbers mean nothing; the point is that every step runs. Because
`check_reproduction.py` compares against the real run, it prints `DIFFERENCES FOUND` here, and
that is expected.

## Data in this repository

`results/pipeline/` holds every table of the 2015-2023 run. Files over 2 MB are xz-compressed,
and a compressed file over 48 MB is split into numbered parts, so every file fits in git.
`run_analysis.sh` unpacks them; to do it by hand:

```bash
python -m portstorm archive unpack --src results/pipeline --out data/processed
```

| file | one row per | contents |
|---|---|---|
| `storm_exposure.csv` | port × cyclone | exposure period (500 km buffer), closest distance, wind, SSHS in the window and over the storm's life, landfall |
| `storm_covariates.csv` | port × cyclone | surge, wind and rainfall at the nearest NOAA tide gauge and ASOS station |
| `storm_track_6h.csv` | cyclone × port × 3 h | distance from the eye to each port within 500 km, wind, SSHS |
| `port_daily_calls.csv` | port × day | port calls, distinct vessels, median stay, vessels present |
| `port_daily_emissions.csv` | port × day | fuel by engine (main, LNG pilot, auxiliary, boiler), CO2 |
| `port_daily_emissions_by_class.csv` | port × day × class × scrubber | the same by ship class and scrubber type |
| `port_daily_sulfur.csv` | port × day | SO2 to air, to wash water, retained, with scenario bounds |
| `port_daily_sulfur_by_class.csv` | port × day × class | the same by ship class |
| `port_daily_gaps.csv` | port × day | vessel-time the fuel model credited, and left unobserved (gaps beyond its fill rules) |
| `tiers/emissions_by_zone.csv` | day × port complex × tier × class × scrubber | hours, fuel and CO2 at berth, in the channel, at anchor, in the offshore hold, offshore |
| `tiers/tier_daily_sulfur.csv` | day × port complex × tier | SO2 by tier |
| `tiers/me_load_by_zone.csv` | day × port complex × tier × class | tankers and cargo ships at the 87 complexes with a cyclone event: ship-hours, hours and load with the main engine on, generator and boiler fuel as modelled and at sea-mode power (arrival-management model) |
| `tiers/weather_penalty.csv` | day × port complex × class × GHG4 class | open water on the storm days ± 2 of every event and the same days of every year: main-engine fuel and CO2 without and with the storm weather penalty, hours by penalty status (`weather_penalty_cb.csv`: block coefficients) |
| `frontiers/frontier_zone_bands.csv` | day × port complex × tier × cell grid × distance band × class | messages, ship-hours and CO2 by distance from the port (bands 0-25, 25-50, 50-100, 100-150, 150-200, 200-300, > 300 km) |
| `frontiers/frontier_reception.csv` | day × port complex × tier | messages, vessels, credited and unobserved hours and gaps of the ships in the fuel model, all and moving |
| `frontiers/frontier_raw_ais.csv` | day × port complex × tier × vessel group | the same for every vessel in the raw AIS: ships in the fuel model, tugs, towboats, offshore supply, dredges, fishing, pleasure, other |
| `frontiers/frontier_other_imo.csv` | year × port complex × tier × IMO | ships of class "other" in the fuel model: GHG4 class, hours, CO2 |
| `frontiers/frontier_waiting_spells.csv` | waiting spell × window | tankers and cargo ships waiting at seven Lower Mississippi and Sabine-Neches complexes after hurricanes and on the same days of other years: hours, CO2, next berth and port calls |
| `frontiers/frontier_freeport_delta_vessels.csv` | vessel × tier | every vessel in Port Freeport's study region on 9-10 October 2020 (Delta), with its previous and next call |
| `elasticity/` | – | cargo and tanker emissions on cargo and tanker traffic: `summary.txt` (elasticity, decomposition, dose-response, placebo), `elasticity_windows.csv` (one row per port × cyclone window), `window_*.csv`, and one folder per fuel and SO2 measure |
| `elasticity_all_vessels/` | – | the same with every ship in the fuel model on the emission side |
| `resilience_<measure>/` | port × cyclone | CyPort disruption and recovery metrics, the paper's rule (95% interval) |
| `resilience_<measure>_cyport/` | port × cyclone | the same in the setting CyPort's released data follows |

Traffic counts cargo ships and tankers only; emissions cover every registered ship, so compare
them through `--classes cargo,tanker` (as `elasticity/` does). Floats have 6 significant figures.

The analysis outputs in `results/`:

| folder | contents |
|---|---|
| `figures/` | the 15 figures: `fig1`-`fig4` main text, `ed1`-`ed7` extended data, `supp1`-`supp4` supplementary |
| `tables/` | Supplementary Tables 1-4 (CSV, and 2-4 as one workbook) |
| `source_data/` | the table behind every figure |
| `numbers/` | the tables behind numbers quoted in the text |

## Fuel model

`portstorm fuel` follows the bottom-up method of the Fourth IMO GHG Study 2020 (GHG4). Every
parameter is in `portstorm/ghg4_tables.py`, with its table and page in the report.

- **Ships.** The S&P StatCode5 gives the GHG4 class (Table 6), and DWT or GT the size bin
  (Table 8). Installed power and design speed are the Table 35 averages for the bin. Ships with
  DWT 0 in S&P (tugs, fishing vessels, yachts and other small craft) are left out, as in EPA's
  large-ship inventory.
- **Phase** (Table 16) comes from speed, main-engine load and distance to port and coast. Below
  1 kn the tier map decides between berth and anchorage, and a tanker of 120,000 DWT or more
  stopped in a lightering area is at berth.
- **Main engine.** Eq. (8) with draught, weather and fouling corrections; while the ship moves,
  its load is at least 2%, as in EPA's port emissions inventory guidance.
- **Auxiliary engines and boilers.** Table 17 power by class, size and phase.
- **Fuel.** Table 18 (MDO inside the ECA, HFO on scrubber ships after fitting), Table 19 SFC with
  the load curve of Eq. (10), Table 21 CO2 factors.
- **Time.** Each message stands for the time to the ship's next message. Gaps of up to 72 h are
  filled for a ship that stays put and of up to 6 h for a moving ship; longer gaps are unobserved
  time (`portstorm gaps`).

Reference files in `portstorm/data/`: `ports.csv` (port positions, for the distance to port),
`coast_points.csv` (Natural Earth 10m coastline, public domain) and `lightering_areas.geojson`
(the four lightering zones of 33 CFR 156.300, and a 10 nm circle around each named lightering
area).

## Reproduce from raw data

### 1. Prepare the data

Everything goes into one input folder, here `data/`:

```
data/
├── ais/2015/AIS_2015_01_01.zip ... ais/2023/AIS_2023_12_31.zip    public, about 1 TB
├── usace_principal_ports.geojson                                  public
├── ibtracs.NA.csv                                                 public
├── commercial/sp_global_export.csv                                licensed, you provide
├── commercial/scrubber_fleet.xlsx                                 licensed, you provide
├── era5/era5_wind_<year>_<month>.nc                               public, fetched by the pipeline (Copernicus CDS key)
├── fleet_registry.csv                                             built from the two above (step 4)
└── scrubber_install_dates.csv                                     built from the two above (step 4)
```

**Public data.** NOAA MarineCadastre daily AIS, 2015-2023 (3,287 daily files of about 0.3 GB);
the USACE Principal Ports polygons; IBTrACS v04r01, North Atlantic. Downloads resume, and files
already present are skipped:

```bash
python -m portstorm download reference --out data/
python -m portstorm download ais --start 2015-01-01 --end 2023-12-31 --out data/ais
python -m portstorm download cyport --out data/cyport     # only for `portstorm cyport compare`
```

**Commercial data.** The fuel model needs each ship's type, size, draught, build year and
scrubber. We took them from two licensed sources that cannot be redistributed. Put them here, with at
least these columns (other columns are ignored):

`data/commercial/sp_global_export.csv`: S&P Global (Sea-web) vessel export, CSV, one row per ship.

| column | used for |
|---|---|
| `IMO_Number` | the join key to AIS |
| `Stat_Code_5` | StatCode5 ship type, which gives the GHG4 class and LNG engines |
| `DWT` | deadweight (t), which sets the GHG4 size bin; ships with 0 are left out |
| `GT` | gross tonnage, which sets the size bin of cruise ships, ferries and yachts |
| `Draught` | summer draught (m), for the draught correction of main-engine power |
| `Ship_Status` | `In Service/Commission` marks delivered ships |
| `Ship_Status_Effective_Date` | build year of delivered ships; for the others it is imputed from their IMO-number block |
| `Length`, `Length_Overall_LOA`, `Breadth`, `Displacement` | Froude number and displacement volume of the storm weather penalty (`weather penalty`; optional) |
| `Shiptype_Level_5` | ship type of vessels outside the fuel model (`revision raw-ais`; optional) |

`data/commercial/scrubber_fleet.xlsx`: Clarksons World Fleet Register scrubber listing,
sheet `Listing (2)` (a CSV export also works; another sheet name goes to `--sheet`), one row per
scrubber-fitted ship.

| column | used for |
|---|---|
| `IMO Number` | the join key |
| `SOx Scrubber Technology Type` | `Open Loop`, `Closed Loop`, `Hybrid`, ... ; decides where the SO2 goes |
| `Built Date` | install date of scrubbers fitted at build |
| `SOx Scrubber Retrofit Indicator` | `Y` for retrofits |
| `SOx Scrubber Retrofit Date` | install date of retrofits (optional) |
| `SOx Scrubber Status` | only `Fitted` rows are kept (optional) |

`run_pipeline.sh` builds the registry (year of build, scrubber technology) and the install dates
from these two files when they are missing; by hand:

```bash
python -m portstorm fleet --sp data/commercial/sp_global_export.csv \
    --scrubber data/commercial/scrubber_fleet.xlsx \
    --out data/fleet_registry.csv --install-dates data/scrubber_install_dates.csv
```

Without these licences, any two files with these columns will do; `python -m portstorm fake`
writes small examples of both. Ships missing from the vessel export get no fuel, so coverage
decides how comparable the emission levels are: ours covers 99.5% of the IMO-carrying hulls that
called at U.S. ports.

**NOAA station data.** The storm covariates (surge, wind, rainfall) are fetched from the NOAA
CO-OPS and Iowa Environmental Mesonet ASOS services during the run, so that stage needs a
network connection. Responses are cached in `data/work/cache/`.

**ERA5 wind.** The storm weather penalty uses ERA5 hourly 10 m wind from the Copernicus Climate
Data Store, about 1,700 days in 63 monthly files. `weather download` needs `pip install -e .[weather]`,
a CDS key in `~/.cdsapirc` and the ERA5 licence accepted on the dataset page ("ERA5 hourly data on
single levels from 1940 to present"); months already in `data/era5/` are skipped.

### 2. Run the pipeline

```bash
WORKERS=8 bash run_pipeline.sh data         # writes data/processed/, per-day files in data/work/
```

| step | command | writes |
|---|---|---|
| 1 | `calls extract`, `calls visits` | `port_daily_calls.csv`: CyPort-style port calls and vessels present |
| 2 | `storms` | `storm_exposure.csv`, `storm_track_6h.csv`: port-cyclone interactions, 500 km buffer |
| 3 | `resilience`, `cyport validate` | `resilience_port_calls*/`, `resilience_vessels_present*/` |
| 4 | `fleet`, `tiers` | `fleet_registry.csv`, `scrubber_install_dates.csv`; the tier map in `data/work/` |
| 5 | `fuel` | per-message fuel and CO2, one file per day in `data/work/fuel/` |
| 6 | `zones --ports` | `port_daily_emissions*.csv`, then `resilience_co2_t*/`, `resilience_fuel_t*/` |
| 7 | `gaps`, `window` | `port_daily_gaps.csv`, `elasticity_all_vessels/window_discard_share.csv` |
| 8 | `sulfur` | `port_daily_sulfur*.csv` (GHG4 Eq. 15 with per-ship scrubber dates) |
| 9 | `elasticity`, `window` | `elasticity/`, `elasticity_all_vessels/` |
| 10 | `zones --tier-map`, `sulfur` | `tiers/emissions_by_zone.csv`, `tiers/tier_daily_sulfur.csv` |
| 11 | `load` | `tiers/me_load_by_zone.csv` |
| 12 | `weather download`, `weather penalty` | `tiers/weather_penalty.csv` (Kwon 2008 speed loss from ERA5 wind) |
| 13 | `revision tables`, `revision raw-ais`, `revision vessels` | `frontiers/frontier_*.csv` (revision analyses) |
| 14 | `covariates` | `storm_covariates.csv` |

Every stage is `python -m portstorm <command> --help`. The per-day stages (1, 5, 6, 7, 10-13) take
roughly 15-20 minutes per year of AIS at 8 workers, with about 4 GB of memory per worker. They
skip days already written, so an interrupted run resumes where it stopped, and `fuel` takes
`--start`/`--end` to split the work by year across machines.

### 3. Run the analysis

```bash
bash run_analysis.sh
```

Files in `data/processed/` that are newer than the archives are kept, so this analyses your run
rather than ours. Step 05 uses the revised arrival-management fuel model (v1.1.0: load-dependent
SFC with the 2% load floor, generator and boiler fuel at sea-mode power on the approach);
`ARRIVAL_MODEL=v1.0.0` gives the submitted version (main-engine fuel falls by 1 - r²). Step 06 adds
robustness runs to Fig. S3 and Table S2 (column `run`, `source_data/robust_runs_pooled.csv`): 2020-2021
not baseline years (with and without their events), events without another cyclone in the reference
window, the event window or either, the mean seasonal index, and the storm weather penalty. To store your run in the repository:

```bash
python -m portstorm archive pack --src data/processed --out results/pipeline
```

The revision analyses run after it, from the same tables:

```bash
HURR_DATA=data/processed HURR_OUT=data/analysis bash analysis/run_frontiers.sh
```

They write `revision_frontiers/`, one folder per task (A1-A6, B1-B8) with a README of results and
columns. `panel.py` takes `drop_years` and `overlap_flags` for these runs; the defaults give the
paper's panel.

## Main results

Storm panel (`analysis/`; 339 port-cyclone events, 46 Gulf and Atlantic port areas, 48 cyclones,
2015-2023). CO2 in the storm window against the seasonal normal from storm-free years:

| wind at closest approach | events | CO2 ÷ normal |
|---|---|---|
| tropical storm, < 50 kt | 220 | 0.85 |
| strong tropical storm, 50-63 kt | 52 | 0.72 |
| hurricane, ≥ 64 kt | 67 | 0.47 |

Elasticity (`results/pipeline/elasticity/`; 26 ports, 85 cyclones):

| | value | 95% interval |
|---|---|---|
| elasticity of CO2 to vessels present, cargo and tanker ships | 1.31 | 1.19 – 1.43 |
| same, placebo windows (8 time shifts) | 0.95 – 1.25 | |
| elasticity of total SO2 | 1.48 | 1.31 – 1.67 |
| CO2 in storm window ÷ normal, ports within 100 km of the eye | 0.78 | |
| CO2 below normal over all 676 storm windows | 94,444 t | |

When traffic falls 10% during a storm, cargo and tanker CO2 falls about 13%, mostly because
the ships that stay remain for fewer hours. Sulfur falls faster still because scrubber ships,
burning 3.5% sulfur fuel, leave in greater proportion. Service, offshore and other non-merchant
ships barely respond, so total port emissions including them track traffic less closely (b = 0.88).

On CyPort's own released inputs, `resilience --threshold cyport --interval-width 0.80
--backend prophet` matches their disruption rate to within 1.2 percentage points and their
total impact at a median ratio of 0.98. Their released metrics differ from their paper in three
ways, all reproduced by the `cyport` setting: days are flagged against an 80% interval (Prophet's
default) rather than 95%, the impact is measured against the prediction rather than the lower
bound, and a day with no change counts as recovery.

## License

Copyright (c) 2026 the authors. All rights reserved. The code and the result files are provided for
peer review only; see `LICENSE`. Natural Earth data are in the public domain.
