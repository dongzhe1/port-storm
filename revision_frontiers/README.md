# revision_frontiers

Revision analyses on port-storm v1.0.0 (`analysis/`, `results/pipeline`). Settings throughout: 339 events, 46 ports,
five zones, `panel.DEFAULT`, 1,000 bootstrap draws, 2,000 placebo draws. Scripts: `analysis/frontiers_A*.py` and
`frontiers_B*.py`, shared code in `analysis/frontiers.py` and `analysis/arrival.py`, new switches in `analysis/panel.py`
(`drop_years`, `overlap_flags`, `weather_penalty_z`; defaults reproduce v1.0.0). Part C (v1.1.0, main analysis) is at the end.

General settings: 339 events at 46 ports, five zones, `panel.DEFAULT`, 1,000 bootstrap draws resampling cyclones, 2,000
placebo draws. Default rows reproduce the ratios of Table S2; intervals of zone rows can differ from Table S2 in the
second decimal because Fig. 2 draws its own random stream. Each new option is a switch with a default that reproduces
v1.0.0; `check_reproduction.py` prints REPRODUCED.

Common columns. `cyclone_class`: Tropical storm <50 kt, Strong TS 50–63 kt, Hurricane ≥64 kt, All. `window`: prep
(day −2 to −1), storm (day 0 to k−1), after (k to k+9), event30 (−2 to k+29). `zone`: port (berths), channel, anchorage,
offshore_hold, offshore (open water), total, waiting (anchorage + offshore_hold). `measure`: hours or co2. `observed`, `expected`:
pooled sums over events (t CO2 or ship-hours); `ratio` = observed/expected (1.00 = normal); `lo`, `hi`: 95% bootstrap interval
over events. `zone_share_of_baseline_co2`: the zone's share of expected CO2 over prep + storm + after.
`robust_normals_rows.csv` has the layout of `results/source_data/robust_normals.csv`.

## A1 COVID years
Result. Run A keeps 307 events (205 / 48 / 54 tropical storms / strong TS / hurricanes), Run B 125 (90 / 22 / 13).
Hurricane study-region CO2, default / Run A / Run B: storm 0.470 / 0.518 / 0.433; after 1.077 / 1.069 / 1.166; event30
1.010 / 1.012 / 1.030. The storm-window decline holds; Run B rests on 13 hurricane events.
- `pooled_ratios.csv` — `run`: default; Run A (2020, 2021 never baseline years); Run B (Run A without 2020–2021 seasons).
- `robust_normals_rows.csv`, `events_kept.csv` (events per class and run).

## A2 Overlapping cyclones
Result. (a) flags 96 events (48 / 11 / 37 by class), (b) 68 (51 / 2 / 15). Hurricanes, all / without (a) / without (b) /
without either (67 / 30 / 52 / 17 events): study-region CO2 storm 0.470 / 0.495 / 0.477 / 0.519, after 1.077 / 0.988 /
1.093 / 1.005, event30 1.010 / 0.976 / 1.020 / 0.988; waiting-zone CO2 after 1.417 / 1.606 / 1.371 / 1.474, event30
1.204 / 1.349 / 1.209 / 1.333. Without (a) the after-window rise of the study-region total goes away; the waiting-zone
rise stays. Without (b) the hurricane storm-window decline is 52% (0.477).
- `event_flags.csv` — (a) `ref_overlap`: another cyclone within 250 km whose exposure overlaps days 45–11 before the
  storm window; (b) `window_overlap`: another event of the port (≤200 km, ≥34 kt) whose storm window lies inside day −2
  to day 30 after the storm window. Names of the other cyclones in the `_cyclones` columns.
- `window_overlap_definitions.csv` — counts of (b) and the hurricane storm-window CO2 ratio under four definitions.
- `pooled_ratios.csv`, `robust_normals_rows.csv`, `events_kept.csv` — all events, without (a), without (b), without either.

## A3 Normal level
Result. Placebo ratio, waiting zones over event30, CO2: median 1.030 (hurricanes) and 1.051 (all classes), as in the
paper; mean 0.952 and 0.931. The drift follows the index: the median-based normal is lower than the mean-based one
(hurricanes: 0.96–0.98 at anchorages, 0.70–0.77 in offshore holding), because baseline days with zero CO2 are common
(hurricanes / all classes: anchorages 20% / 23%, offshore holding 53% / 49%). Observed under the mean, hurricanes, after
window: anchorage CO2 1.348 (1.251–1.479), hours 1.345; offshore holding CO2 1.080 (0.578–1.477), hours 1.092
(0.607–1.609); event30: anchorage CO2 1.194, offshore holding 0.698. Hurricane waiting-zone event30 excess: median
32,334 t raw, 27,551 t net of placebo; mean 19,168 t raw, 27,429 t net. After the placebo adjustment both indices give
about 27,500 t.
- `placebo_ratios.csv` — placebo dates; `run`: median (default, published), mean (mean seasonal index).
- `observed_waiting_zones.csv` — observed events; `run`: median (default), mean.
- `placebo_adjusted_excess.csv` — `excess_co2_net_of_placebo` = observed − placebo_ratio × expected.
- `zero_days_and_index_ratio.csv` — baseline days with zero CO2 and the median/mean ratio of the normal, by zone.

## A4 Multiple testing
Result. 224 pooled rows, 122 of them in Table S2; 54 of the 122 have q < 0.05. Hurricanes, offshore holding, after
window: 33 of 67 events have nonzero baseline traffic; Laura (2020) at Lake Charles carries 73% of the pooled excess
(2,119 of 2,893 t); without it the ratio is 1.15 (leave-one-out 1.15–1.96); p = 0.21, q = 0.32. Anchorages after
hurricanes: p = 0.0005.
- `permutation_p_values.csv` — 2,000 draws, one placebo year per event; `p_perm` = (count + 1)/(n + 1); BH q over all
  rows and over the Table S2 rows (`in_table_s2`).
- `offshore_hold_after_hurricanes_events.csv`, `_summary.csv` — per-event offshore-hold CO2 after hurricanes, share of
  the pooled excess, leave-one-out.

## A5 Delta at Freeport
Result. Freeport, 9–10 Oct 2020 (baseline years 2015, 2016, 2018, 2022, 2023): study-region CO2 3,173 t against 2,078 t
expected (1.53), ship-hours 1.60. Open water 2,797 against 1,603 t; tankers 1.41, cargo 1.95; berths 0.80. Neighbours,
CO2 (ship-hours): Houston 0.98 (1.08), Galveston 1.01 (0.90), Texas City 1.00 (1.50), Lake Charles 0.69 (0.60), Port
Arthur 0.43 (1.31), Beaumont 0.17 (1.70). Traffic fell at the ports near Delta's landfall and rose in Freeport's open
water; B8 shows the ships.
- `delta_storm_window_by_zone_class.csv` — storm window 9–10 Oct 2020, by port, zone and ship class.
- `delta_events_at_these_ports.csv` — Delta's event at each nearby port.

## A6 Zone shares, Irma at Canaveral
Result. R1-10: yes, the Section 2.2 shares are all port-days 2015–2023 at the 46 study ports (zone tables of
zones.py): berths 24.3%, channels 10.4%, anchorages 5.5%, offshore holding 1.5%, open water 58.2%. Expected CO2 over prep
+ storm + after: 339 events 23.4 / 10.6 / 5.4 / 1.3 / 59.2%; 67 hurricanes 18.4 / 12.1 / 5.6 / 0.7 / 63.2%. The 6% of
Section 3.2 is the hurricane basis (6.3%); anchorages plus offshore holding over all port-days are 7.0% (the 8% adds two
separately rounded shares). R1-11: Irma's storm window at Canaveral was 10–11 Sep 2017 (baseline years 2015, 2018, 2021,
2023). Fuel-model ships logged about 300 ship-hours a day on 5–6 Sep, 68 on 8 Sep, 5 on 9 Sep, none on 10–11 Sep and 61
on 12 Sep; no hours were discarded by the gap rule in the event year. Other AIS vessels kept reporting (B1), so the
storm window had no ships rather than no reception.
- `zone_shares.csv` — `basis`: all port-days 2015–2023 at the 46 ports; expected values of the 339 events; of the hurricanes.
- `irma_canaveral_zones_daily.csv`, `irma_canaveral_gaps_daily.csv` — 5–15 Sep, event year and baseline years.

## B tasks: inputs
B3 and B4 read two new pipeline tables, `tiers/me_load_by_zone.csv` (`portstorm load`) and `tiers/weather_penalty.csv`
(`portstorm weather`), now in `results/pipeline`. B1, B2 and B5–B8 read summary tables built from the AIS and fuel-model
message files by `portstorm revision tables|raw-ais|vessels` (`frontiers/frontier_*.csv`, in `results/pipeline/frontiers`;
read from `$HURR_DATA/frontiers` or `FRONTIER_TABLES`). New series are scored with the
normal of the paper for the same 339 events (`frontiers.series_run`); `delta` = observed − expected.

## B1 AIS reception
Result. Hurricanes, storm window, study region, ships in the fuel model: messages 0.636, ship-hours 0.668, distinct ships
0.560, unobserved hours 0.640, gaps 0.653; unobserved share of ship-hours 4.7% expected, 4.6% observed. Moving ships:
messages 0.512, hours 0.508. Open water: messages 0.588, hours 0.482. Every AIS vessel: messages 0.667, hours 0.730.
Messages fall about as much as ship-hours over the whole region and less in open water; unobserved hours and gaps fall
with traffic instead of rising. Irma at Canaveral: every-AIS messages 12,491 / 12,306 / 11,722 on 9–11 Sep from 26 / 23 /
25 MMSIs (26,880–32,163 a day on 5–6 Sep), while ships in the fuel model sent 13, 0 and 0.
- `reception_model_ships.csv` — ships in the fuel model, by zone. `measure`: n_messages, n_vessels (distinct ships per
  day, summed over days), hours, unobserved_h (gaps beyond the fill rules: > 6 h moving, > 72 h stationary),
  unobserved_h_cap24 (each gap capped at 24 h), n_gaps; `_moving` = main engine on; co2_t.
- `reception_all_ais.csv` — every AIS vessel in the study region (`vclass`: vessel group, `all AIS vessels`), n_mmsi
  instead of n_vessels.
- `messages_vs_hours.csv` — storm and after windows: ratios of messages, ship-hours, vessels, unobserved hours, gaps;
  `messages_per_ship_hour_ratio`; unobserved share of hours (expected, observed).
- `irma_canaveral_daily.csv` — 5–15 Sep 2017 and the same days of the baseline years, by vessel group and zone.

## B2 Destination of waiting vessels
Result. 23% of the waiting CO2 belongs to ships that berth at the port where they wait. Ranking by destination (berth):
Galveston 2,440 t, Lake Charles 2,390, New Orleans 2,137, South Louisiana 1,918, Plaquemines 1,893; Baton Rouge 532 (9th),
Sabine Pass 318 (13th). Paper: Plaquemines 6,588, Galveston 2,353, Lake Charles 2,172, Sabine Pass 1,282, Baton Rouge
1,075. With calls.py: Plaquemines 3,324, Galveston 2,512, New Orleans 2,483, Lake Charles 2,384, Pascagoula 1,011.
Waiting spells (consecutive messages in anchorage or offshore-hold cells) of tankers and cargo ships at Plaquemines, South
Louisiana, New Orleans, Baton Rouge, Sabine Pass, Port Arthur and Beaumont, after windows of the 19 hurricane events of
these ports and the same dates in the baseline years. `definition`: berth = complex of the first berth stay (< 1 kn in
berth cells, ≥ 1 h) within 14 days after the spell (main); call = first port call (visits ≥ 4 h) arriving within 14 days.
The anchorages lie inside the port polygons, so under `call` a vessel that waits and berths at the same port gets its
following call.
- `assigned_by_destination.csv` — hours, CO2, spells, vessels by assigned port × destination; event year and baseline mean
  per year.
- `excess_by_destination.csv` — each event's excess waiting CO2 (tankers and cargo, after window, as in
  `rev_intervention_events.csv`) split as observed × event-year destination shares − expected × baseline shares.
- `port_ranking.csv` — excess by port as in the paper (`excess_paper_t`) and with the seven ports' excess moved to the
  destinations; the other ports keep theirs.

## B3 Arrival management
Result. Hurricanes, ten days after, speed floor 0.6, CO2 saved. T 72 h, W 24 h: v1.0.0 148,525 t (54,007–250,959); main
engine only 128,184 t (−13.7%); revised 135,140 t (49,431–228,543; −9.0%); economizer bound 127,359 t. Main-engine fuel
41,164 t, generator +265 t, boiler −2,499 t (Table 17 sea-mode boiler power is below the modelled waiting-zone power), net
43,397 t, US$28.2 million at US$650. T 24 h, W 24 h: 72,424 → 69,969 t (25,460–118,445). Five ports (120 port-days), T 72
h, W 24 h: 104,130 → 95,114 t. Across the 3 × 3 grid: 35,000–175,000 t (v1.0.0 36,000–196,000). Floor 0.7 gives the same
central value (r = 0.75), floor 0.8 gives 109,650 t. Excess waiting fuel in the study region: 5,892 t (Table S3 interval
2,601–9,474), kept apart from the voyage savings.
- `arrival_scenarios.csv` — `model`: v1.0.0 (1 − r²), revised main engine only (SFC at low load, 2% floor), revised
  (plus sea-mode generator and boiler power for the moved hours), revised with boilers at waiting power (economizer
  bound); `speed_floor` 0.6/0.7/0.8; T × W grid; `subset`: all events of the class, five targeted ports (hurricanes);
  main-engine fuel saved, generator and boiler fuel added, net fuel and CO2 saved with 95% intervals, fuel cost at
  US$450/650/900. v1.0.0 rows reproduce `jit_scenarios.csv` of v1.0.0 (`ARRIVAL_MODEL=v1.0.0`).
- `leave_one_port_out.csv` — hurricanes, T = 24 and 72 h with W = 24 h.
- `excess_waiting_fuel.csv` — net excess waiting hours and fuel inside the study region (the 5,900 t), with intervals.
- `event_inputs.csv` — per event and class: baseline open-water load, generator and boiler change per moved hour.

## B4 Storm weather penalty
Result. Hurricanes, study-region CO2 without / with the penalty: storm window 0.470 / 0.501 (+3.1 pp), event30 1.010 /
1.018 (+0.8 pp); open water, storm window 0.458 / 0.507. Storm window, tropical storms +4.7 pp, strong TS +4.8 pp. Extra
main-engine fuel in hurricane storm windows: +18.6% in the event year against +3.6% on the same days of baseline years.
Open-water messages of moving ships (main engine on, ≥ 3 kn), storm window ± 2 days of every event and the same days of
every other year. ERA5 hourly 10 m wind at the nearest 0.25° cell; Beaufort number; wind direction relative to the course
from consecutive positions (beam where none). Kwon (2008): ΔV/V = Cβ·CU·CForm/100, clipped to 0–0.9; CU from the block
coefficient (`block_coefficients.csv`) and Fn = observed speed / √(g·L), L = registry length; ballast curves when the AIS
draught is < 75% of the registry draught; CForm from the displacement volume. P_storm = P/(1 − ΔV/V)³ on top of η_w and
η_f, at most 98% MCR; SFC at the new load (not for steam turbines). Baseline years get the penalty of their own weather.
- `penalty_pooled.csv` — study region (`total`) and open water, CO2 and main-engine fuel, without (`_calm`) and with
  (`_penalty`) the penalty; `change_pp` = 100 × (ratio_penalty − ratio_calm).
- `extra_fuel_by_type.csv` — open-water main-engine fuel and the penalty's extra fuel by GHG4 class, storm window and
  storm window ± 2 days; event year and baseline mean per year.
- `weather_exposure.csv` — open-water ship-hours and shares with the penalty applied, Beaufort ≥ 8, capped at 98% MCR, no
  wind cell, no registry size, course fallback.

R2-III: no. Main-engine power is P_ref × (AIS draught ratio)^0.66 × (v/v_ref)³ / (η_w·η_f), with η_w fixed per class and
size and η_f = 0.917; a moving ship gets at least 2% load, and a load above 1 is set to 0.98. Nothing in it depends on wind or
waves, so a ship slowed by a storm is given less power.

## B5 Distance from the port; B6 study-region size
Result. The study region has no outer limit at sea: tiers.py assigns every moving cell beyond 25 km and every anchored
cell beyond 100 km to the open water of the nearest complex. 34% of study-region CO2 (all port-days) lies beyond 100 km:
22% at 100–200 km, 12% beyond 200 km. The 100–200 km ring is therefore already in the paper's totals, and the map was
split by distance instead of adding a tier. Hurricanes, CO2, within 100 km / ring / all distances: storm 0.488 / 0.484 /
0.470, after 1.082 / 1.039 / 1.077, event30 1.017 / 1.009 / 1.010; change within 100 km plus ring: storm −95,675 t,
after +44,249 t, event30 +32,798 t. B6, storm-window CO2 cut at 50 / 100 / 150 / 200 km / all distances: hurricanes
0.522 / 0.488 / 0.484 / 0.486 / 0.470, all classes 0.787 / 0.775 / 0.766 / 0.762 / 0.747.
Distance = the tier map's distance of a cell to the nearest port polygon. Open water has no outer limit in the map.
- `B5/distance_band_shares.csv` — share of study-region CO2 and ship-hours by band × zone, all port-days 2015–2023.
- `B5/ring_pooled.csv`, `B5/ring_summary.csv` — `region`: within 100 km, ring 100–200 km, beyond 200 km, all distances
  (the study region of the paper), each scored as its own series; total and open water.
- `B6/region_size_pooled.csv` — Table S2 layout for the region cut at 50, 100, 150 and 200 km and all distances. A cut
  drops the cells beyond it; offshore holding stays 30–100 km (a larger HOLD_KM would need a new map).

## B7 Ships outside the tanker and cargo classes
Result. (a) 'Other ships' are 7.9% of all-ship CO2 at the 46 ports: platform supply ships 37% of 'other', crew/supply
vessels 12%, tugs 9%, articulated pusher tugs 8%, yachts 5%. The two service ports are Greater Lafourche Port ('other' =
81% of its CO2) and Port of Iberia (36%), both mostly platform supply and crew/supply vessels. (b) Gulf ports, 52
hurricane events, study-region ship-hours, storm window: every AIS vessel 0.71, ships in the fuel model 0.66, tugs 0.70,
towboats 0.80, offshore supply 0.80, fishing 0.63, dredges 0.26; after window: every AIS vessel 1.005, tugs 0.94
(anchorages 1.50), towboats 1.04 (anchorages 1.32), offshore supply 1.08, fishing 1.10.
- `other_ship_types.csv` — class 'other' by GHG4 class and S&P ship type: ships, hours, CO2, share of 'other' CO2 and
  of all-ship CO2 (all port-days); the 46 ports, Greater Lafourche and Port of Iberia (the two service ports).
- `vessels_outside_model_gulf.csv` — AIS vessels by group (S&P type where the IMO matches, else AIS type; `model` =
  ships in the fuel model), Gulf ports, hurricanes, ship-hours in the storm and after windows. The `unknown` × offshore_hold after-window
  row comes from one event (Zeta 2020 at Pascagoula: almost no such traffic in the reference window, expected 164,717 h);
  ignore it.

## B8 Freeport during Delta
Result. Nine of the ten emitted most of their CO2 in Freeport's open water. Four were bound for Houston (arrived 10–11
Oct, from Savannah, Miami, Houston and Corpus Christi), two tankers were inbound to Freeport, two vehicle carriers left
Freeport on 10 Oct, and one bulk carrier went on to Corpus Christi.
- `freeport_delta_top10.csv`, `freeport_delta_vessels.csv` — ships in Freeport's study region on 9–10 Oct 2020: GHG4
  class, zone with most CO2 and all zones, hours, CO2, previous and next port call (visits of at least 4 h).

## Part C (v1.1.0): main analysis
`analysis/run_all.sh` rerun on `results/pipeline`; `check_reproduction`: REPRODUCED (339 events, 46 ports, 48 cyclones;
storm-window CO2 0.847 / 0.721 / 0.470).
- Arrival management uses the revised model of B3 (main engine with SFC at low load, 2% floor; sea-mode generator and
  boiler power for the moved hours). `ARRIVAL_MODEL=v1.0.0` in step 05 reproduces `jit_scenarios.csv` and `jit_pairs.csv`
  of v1.0.0 exactly. Table S3 (`supp_table4`) has generator, boiler and net fuel columns and the excess waiting fuel with
  its interval; Fig 5, `rev_intervention_*` (step 12) and C7 (step 11) use main-engine saved − generator − boiler added.
- Step 06 adds the A1 (Run A, Run B), A2 (without (a), (b), either) and B4 (storm weather penalty) runs: rows in
  `robust_normals.csv` (Fig S3 panel b) and, with the mean-index run of A3, Table S2 (`supp_table3`, new `Run` column;
  `source_data/robust_runs_pooled.csv`).
- Pipeline: `portstorm load` (`tiers/me_load_by_zone.csv`) and `portstorm weather download|penalty`
  (`tiers/weather_penalty.csv`, `weather_penalty_cb.csv`, ERA5 via cdsapi, `pip install .[weather]`), in `run_pipeline.sh`
  and `results/pipeline/tiers`; `portstorm revision` (the `frontiers/` tables of B1, B2, B5–B8) in `results/pipeline/frontiers`.
  `analysis/run_frontiers.sh` runs A1–B8 after `run_all.sh`.

Files in `C/`:
- `changes.csv` — every headline number that changed, v1.0.0 and v1.1.0. Arrival management −9% (hurricanes, T 72 h,
  W 24 h: 148,525 → 135,140 t CO2, interval 54,007–250,959 → 49,431–228,543 t; five ports 104,130 → 95,114 t); NOx
  avoided −14% (main-engine fuel saved falls 14%; the boiler fuel saved on the approach adds CO2 but little NOx); C7 −9%. The storm- and after-window ratios do not change.
- `robustness_new_rows.csv` — the new Fig S3 rows against the default, `change_pp`, `over_1pp`. Over 1 pp for hurricanes:
  storm-window CO2 0.470 → 0.433–0.519 across A1, A2 and B4; after-window CO2 1.077 → 0.988 (0.890–1.114) without (a)
  and 1.005 without either, i.e. the +8% after-window rise is not there without reference-window overlap; 1.166 in Run B
  (13 events). B4 raises storm-window CO2 by 4.7, 4.8 and 3.1 pp (tropical storms, strong TS, hurricanes). Offshore-hold
  hours and port calls move most, on 5–30 events.
- `logs/` — step logs of the run and the end of the console output.

Differences not caused by the revision (pandas 3.0.5, numpy 2.3.5, statsmodels 0.15.0; v1.0.0's own steps give the same
here): one tropical-storm event's NOx after window in `decoupling_counts.csv` (no response 203 → 202, coupled 12 → 13),
`het_winners_losers.csv` NOx after window sig_up 10 → 11, `het_determinants.csv` below 1e-5.

## Columns of every file
- `A1/events_kept.csv`: run, Tropical storm <50 kt, Strong TS 50–63 kt, Hurricane ≥64 kt, total
- `A1/pooled_ratios.csv`: run, cyclone_class, window, zone, measure, n_events, observed, expected, ratio, lo, hi, zone_share_of_baseline_co2
- `A1/robust_normals_rows.csv`: variant, outcome, intensity, n, ratio, lo, hi
- `A2/event_flags.csv`: SID, port, season, intensity, ref_overlap, ref_overlap_cyclones, window_overlap, window_overlap_cyclones
- `A2/events_kept.csv`: run, Tropical storm <50 kt, Strong TS 50–63 kt, Hurricane ≥64 kt, total
- `A2/pooled_ratios.csv`: run, cyclone_class, window, zone, measure, n_events, observed, expected, ratio, lo, hi, zone_share_of_baseline_co2
- `A2/robust_normals_rows.csv`: variant, outcome, intensity, n, ratio, lo, hi
- `A2/window_overlap_definitions.csv`: definition, events_flagged, hurricanes_flagged, hurricane_storm_co2_ratio_all, hurricane_storm_co2_ratio_unflagged
- `A3/observed_waiting_zones.csv`: run, cyclone_class, window, zone, measure, n_events, observed, expected, ratio, lo, hi, zone_share_of_baseline_co2
- `A3/placebo_adjusted_excess.csv`: statistic, cyclone_class, zone, events, observed_co2, expected_co2, ratio, placebo_ratio, excess_co2_raw, excess_co2_net_of_placebo
- `A3/placebo_ratios.csv`: run, cyclone_class, window, zone, measure, n_events, observed, expected, ratio, lo, hi, zone_share_of_baseline_co2
- `A3/zero_days_and_index_ratio.csv`: cyclone_class, zone, window, baseline_days, zero_co2_days, zero_share, expected_co2_median, expected_co2_mean, median_over_mean
- `A4/offshore_hold_after_hurricanes_events.csv`: SID, port, season, obs_hours, exp_hours, obs_co2, exp_co2, excess_co2, share_of_pooled_excess
- `A4/offshore_hold_after_hurricanes_summary.csv`: hurricane_events, events_nonzero_baseline, pooled_ratio, pooled_excess_co2, largest_event, largest_event_excess_co2, largest_event_share, ratio_without_largest, leave_one_out_min, leave_one_out_max
- `A4/permutation_p_values.csv`: cyclone_class, window, zone, measure, n_events, n_events_with_placebo, ratio, null_median, null_2_5, null_97_5, p_perm, q_bh_all_rows, in_table_s2, q_bh_table_s2
- `A5/delta_events_at_these_ports.csv`: port, start, end, min_dist_km, wind_at_closest_kt, obs_co2, exp_co2, obs_hours, exp_hours, co2_ratio, hours_ratio
- `A5/delta_storm_window_by_zone_class.csv`: port, window, baseline_years, vclass, tier, measure, obs, expected, delta, ratio
- `A6/irma_canaveral_gaps_daily.csv`: date, year_role, port, n_messages, n_vessels, hours_credited, hours_discarded, n_gaps_over, discard_share
- `A6/irma_canaveral_zones_daily.csv`: date, year_role, tier, vclass, n_messages, n_vessels_in_cell, hours, fuel_t, co2_t
- `A6/zone_shares.csv`: basis, window, measure, zone, share
- `B1/irma_canaveral_daily.csv`: year_role, year, day, date, vessels, zone, n_messages, n_vessels_or_mmsi, hours, unobserved_h_cap24, n_gaps
- `B1/messages_vs_hours.csv`: cyclone_class, window, zone, ratio_messages, ratio_ship_hours, ratio_vessels, ratio_unobserved_hours, ratio_gaps, messages_per_ship_hour_ratio, unobserved_share_expected, unobserved_share_observed, vessels
- `B1/reception_all_ais.csv`: cyclone_class, window, vclass, zone, measure, n_events, observed, expected, delta, ratio, lo, hi
- `B1/reception_model_ships.csv`: cyclone_class, window, zone, measure, n_events, observed, expected, delta, ratio, lo, hi
- `B2/assigned_by_destination.csv`: definition, assigned_port, destination, hours_event_year, co2_t_event_year, spells_event_year, vessels_event_year, hours_baseline_mean_per_year, co2_t_baseline_mean_per_year
- `B2/excess_by_destination.csv`: definition, destination, observed, expected, excess
- `B2/port_ranking.csv`: port, excess_paper_t, rank_paper, excess_berth_t, rank_berth, excess_call_t, rank_call, in_paper_top5
- `B3/arrival_scenarios.csv`: window, intensity, subset, n_pairs, model, speed_floor, T_h, W_h, net_excess_wait_h, main_engine_fuel_saved_t, generator_fuel_added_t, boiler_fuel_added_t, fuel_saved_t, fuel_lo, fuel_hi, co2_saved_t, co2_lo, co2_hi, cost_saved_usd_450, cost_lo_usd_450, cost_hi_usd_450, cost_saved_usd_650, cost_lo_usd_650, cost_hi_usd_650, cost_saved_usd_900, cost_lo_usd_900, cost_hi_usd_900
- `B3/event_inputs.csv`: SID, port, window, vclass, net_excess_wait_h, wait_h_obs, wait_h_exp, net_excess_wait_fuel_t, f_main_t_per_h, storm, season, intensity, open_water_on_hours_baseline, load_baseline, waiting_hours_event_year, d_ae_t_per_h, d_boiler_t_per_h, load_baseline_filled, d_ae_t_per_h_filled, d_boiler_t_per_h_filled
- `B3/excess_waiting_fuel.csv`: window, intensity, n_pairs, net_excess_wait_h, wait_h_lo, wait_h_hi, net_excess_wait_fuel_t, fuel_lo, fuel_hi, net_excess_wait_co2_t
- `B3/leave_one_port_out.csv`: T_h, W_h, speed_floor, model, port_left_out, n_pairs, co2_saved_t
- `B4/block_coefficients.csv`: ghg4_class, block_coefficient
- `B4/extra_fuel_by_type.csv`: cyclone_class, window, ghg4_class, me_fuel_t_event_year, extra_me_fuel_t_event_year, extra_pct_event_year, me_fuel_t_baseline_mean_per_year, extra_me_fuel_t_baseline_mean_per_year, extra_pct_baseline
- `B4/penalty_pooled.csv`: cyclone_class, window, zone, measure, n_events, observed_calm, expected_calm, delta_calm, ratio_calm, lo_calm, hi_calm, observed_penalty, expected_penalty, delta_penalty, ratio_penalty, lo_penalty, hi_penalty, change_pp
- `B4/weather_exposure.csv`: period, hours, hours_penalty_applied, hours_bn8_plus, hours_capped, hours_no_wind, hours_no_registry_size, hours_course_fallback, me_fuel_t, me_fuel_storm_t, co2_t, co2_storm_t, share_penalty_applied, share_bn8_plus, share_capped, share_no_wind, share_no_registry_size, share_course_fallback, cyclone_class, window, n_events
- `B5/distance_band_shares.csv`: band, zone, share_of_ship_hours, share_of_co2
- `B5/ring_pooled.csv`: cyclone_class, window, region, zone, measure, n_events, observed, expected, delta, ratio, lo, hi
- `B5/ring_summary.csv`: cyclone_class, window, measure, delta: all distances (paper), delta: beyond 200 km, delta: ring 100-200 km, delta: within 100 km, expected: all distances (paper), expected: beyond 200 km, expected: ring 100-200 km, expected: within 100 km, ratio: all distances (paper), ratio: beyond 200 km, ratio: ring 100-200 km, ratio: within 100 km, delta: within 100 km + ring, ratio: within 200 km
- `B6/region_size_pooled.csv`: cyclone_class, window, region, zone, measure, n_events, observed, expected, delta, ratio, lo, hi
- `B7/other_ship_types.csv`: scope, ghg4_class, sp_shiptype, n_ships, hours, co2_t, share_of_other_co2, share_of_all_ship_co2
- `B7/vessels_outside_model_gulf.csv`: cyclone_class, window, vessel_group, measure, zone, n_events, observed, expected, delta, ratio, lo, hi
- `B8/freeport_delta_top10.csv`: imo, mmsi, ghg4_class, vclass, hours, co2_t, zones, main_zone, previous_call_port, previous_call_departure, next_call_port, next_call_arrival
- `B8/freeport_delta_vessels.csv`: imo, mmsi, ghg4_class, vclass, hours, co2_t, zones, main_zone, previous_call_port, previous_call_departure, next_call_port, next_call_arrival
- `C/changes.csv`: item, file, v1_0_0, v1_1_0, change_pct, change_pp, unit
- `C/robustness_new_rows.csv`: variant, outcome, intensity, n, ratio, lo, hi, default_ratio, change_pp, over_1pp
