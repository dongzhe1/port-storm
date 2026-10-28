"""
Parameter tables from the Fourth IMO GHG Study 2020 (IMO, 2021), full report and annexes.

Every number below is copied from the report, from the tables listed here with their pages.
Nothing here is fitted or tuned.

  Table 8   ship type and size categories (p. 39-40)
  Table 16  operational phase assignment decision matrix (p. 66)
  Table 17  auxiliary engine and boiler power output by ship type, size and mode (p. 68-69)
  Table 18  fuel switches in ECAs (p. 70)
  Table 19  SFC_base by engine type, fuel type and year of build (p. 70-71)
  Eq. (10)  main-engine load correction of SFC (p. 71)
  Table 21  fuel-based CO2 emission factors (p. 74)
  Table 35  average main-engine power and design speed per size bin, 2018 fleet (p. 98-101)
  Table 44  weather and fouling correction factors (Annex L, p. 407-408)
  Sec. 2.2.5 speed-power correction factor delta_w (p. 65), load and speed caps (p. 65),
            auxiliary decision tree for small engines (p. 68), 7% MCR cut-off (p. 72)
"""
from __future__ import annotations

import numpy as np

INF = np.inf


SIZE_UNIT = {
    "Bulk carrier": "dwt", "Chemical tanker": "dwt", "Container": "teu",
    "General cargo": "dwt", "Liquefied gas tanker": "cbm", "Oil tanker": "dwt",
    "Other liquids tankers": "dwt", "Ferry-pax only": "gt", "Cruise": "gt",
    "Ferry-RoPax": "gt", "Refrigerated bulk": "dwt", "Ro-Ro": "dwt", "Vehicle": "gt",
    "Yacht": "gt", "Service - tug": "gt", "Miscellaneous - fishing": "gt",
    "Offshore": "gt", "Service - other": "gt", "Miscellaneous - other": "gt",
}

SIZE_UPPER = {
    "Bulk carrier":          [10000, 35000, 60000, 100000, 200000, INF],
    "Chemical tanker":       [5000, 10000, 20000, 40000, INF],
    "Container":             [1000, 2000, 3000, 5000, 8000, 12000, 14500, 20000, INF],
    "General cargo":         [5000, 10000, 20000, INF],
    "Liquefied gas tanker":  [50000, 100000, 200000, INF],
    "Oil tanker":            [5000, 10000, 20000, 60000, 80000, 120000, 200000, INF],
    "Other liquids tankers": [1000, INF],
    "Ferry-pax only":        [300, 1000, 2000, INF],
    "Cruise":                [2000, 10000, 60000, 100000, 150000, INF],
    "Ferry-RoPax":           [2000, 5000, 10000, 20000, INF],
    "Refrigerated bulk":     [2000, 6000, 10000, INF],
    "Ro-Ro":                 [5000, 10000, 15000, INF],
    "Vehicle":               [30000, 50000, INF],
    "Yacht": [INF], "Service - tug": [INF], "Miscellaneous - fishing": [INF],
    "Offshore": [INF], "Service - other": [INF], "Miscellaneous - other": [INF],
}


TABLE35 = {
    "Bulk carrier": [(4271, 1796, 11.8), (27303, 5941, 13.8), (49487, 8177, 14.3),
                     (76147, 9748, 14.4), (169868, 16741, 14.5), (251667, 20094, 14.6)],
    "Chemical tanker": [(4080, 987, 12.2), (7276, 3109, 12.9), (15324, 5101, 13.8),
                        (32492, 8107, 14.7), (48796, 8929, 14.6)],
    "Container": [(8438, 5077, 16.0), (19051, 12083, 19.0), (34894, 20630, 21.1),
                  (52372, 34559, 23.1), (74661, 52566, 24.6), (110782, 57901, 23.9),
                  (149023, 61231, 23.8), (179871, 60202, 20.2), (195615, 60210, 20.3)],
    "General cargo": [(2104, 1454, 11.1), (6985, 3150, 12.7), (13423, 5280, 14.0),
                      (36980, 9189, 15.0)],
    "Liquefied gas tanker": [(8603, 2236, 14.2), (52974, 12832, 16.4), (83661, 30996, 19.0),
                             (121977, 36735, 19.2)],
    "Oil tanker": [(3158, 966, 11.4), (6789, 2761, 12.1), (14733, 4417, 12.9),
                   (43750, 8975, 14.6), (72826, 11837, 14.8), (109262, 13319, 14.8),
                   (155878, 17446, 15.1), (307866, 27159, 15.5)],
    "Other liquids tankers": [(3450, 687, 9.6), (10813, 2034, 13.6)],
    "Ferry-pax only": [(4034, 1152, 19.3), (102, 3182, 26.2), (354, 2623, 14.5),
                       (1730, 6539, 16.2)],
    "Cruise": [(3115, 911, 12.7), (867, 3232, 13.8), (4018, 19378, 19.0),
               (8249, 51518, 21.8), (10935, 67456, 21.3), (13499, 73442, 22.0)],
    "Ferry-RoPax": [(2720, 1383, 13.0), (832, 5668, 17.4), (1891, 12024, 21.6),
                    (3952, 15780, 20.3), (6364, 28255, 22.6)],
    "Refrigerated bulk": [(2409, 793, 12.1), (3986, 3223, 14.7), (7476, 6206, 17.4),
                          (12612, 11505, 20.2)],
    "Ro-Ro": [(1406, 1618, 11.2), (6955, 9909, 17.6), (12101, 15939, 19.6),
              (27488, 19505, 19.1)],
    "Vehicle": [(5151, 7264, 17.3), (13571, 11831, 19.4), (20947, 14588, 19.9)],
    "Yacht": [(1077, 1116, 16.7)],
    "Service - tug": [(1218, 1086, 11.9)],
    "Miscellaneous - fishing": [(468, 983, 11.7)],
    "Offshore": [(4765, 2010, 13.9)],
    "Service - other": [(2496, 1620, 13.6)],
    "Miscellaneous - other": [(11496, 15301, 18.2)],
}


TABLE17 = {
    "Bulk carrier": [
        (70, 70, 60, 0, 110, 180, 500, 190), (70, 70, 60, 0, 110, 180, 500, 190),
        (130, 130, 120, 0, 150, 250, 680, 260), (260, 260, 240, 0, 240, 400, 1100, 410),
        (260, 260, 240, 0, 240, 400, 1100, 410), (260, 260, 240, 0, 240, 400, 1100, 410)],
    "Chemical tanker": [
        (670, 160, 130, 0, 110, 170, 190, 200), (670, 160, 130, 0, 330, 490, 560, 580),
        (1000, 240, 200, 0, 330, 490, 560, 580), (1350, 320, 270, 0, 790, 550, 900, 660),
        (1350, 320, 270, 0, 790, 550, 900, 660)],
    "Container": [
        (250, 250, 240, 0, 370, 450, 790, 410), (340, 340, 310, 0, 820, 910, 1750, 900),
        (460, 450, 430, 0, 610, 910, 1900, 920), (480, 480, 430, 0, 1100, 1350, 2500, 1400),
        (590, 580, 550, 0, 1100, 1400, 2800, 1450), (620, 620, 540, 0, 1150, 1600, 2900, 1800),
        (630, 630, 630, 0, 1300, 1800, 3250, 2050), (630, 630, 630, 0, 1400, 1950, 3600, 2300),
        (700, 700, 700, 0, 1400, 1950, 3600, 2300)],
    "General cargo": [
        (0, 0, 0, 0, 90, 50, 180, 60), (110, 110, 100, 0, 240, 130, 490, 180),
        (150, 150, 130, 0, 720, 370, 1450, 520), (150, 150, 130, 0, 720, 370, 1450, 520)],
    "Liquefied gas tanker": [
        (1000, 200, 200, 100, 240, 240, 360, 240), (1000, 200, 200, 100, 1700, 1700, 2600, 1700),
        (1500, 300, 300, 150, 2500, 2000, 2300, 2650), (3000, 600, 600, 300, 6750, 7200, 7200, 6750)],
    "Oil tanker": [
        (500, 100, 100, 0, 250, 250, 375, 250), (750, 150, 150, 0, 375, 375, 560, 375),
        (1250, 250, 250, 0, 690, 500, 580, 490), (2700, 270, 270, 270, 720, 520, 600, 510),
        (3250, 360, 360, 280, 620, 490, 770, 560), (4000, 400, 400, 280, 800, 640, 910, 690),
        (6500, 500, 500, 300, 2500, 770, 1300, 860), (7000, 600, 600, 300, 2500, 770, 1300, 860)],
    "Other liquids tankers": [
        (1000, 200, 200, 100, 500, 500, 750, 500), (1000, 200, 200, 100, 500, 500, 750, 500)],
    "Ferry-pax only": [
        (0, 0, 0, 0, 190, 190, 190, 190), (0, 0, 0, 0, 190, 190, 190, 190),
        (0, 0, 0, 0, 190, 190, 190, 190), (0, 0, 0, 0, 520, 520, 520, 520)],
    "Cruise": [
        (1100, 950, 980, 0, 450, 450, 580, 450), (1100, 950, 980, 0, 450, 450, 580, 450),
        (1100, 950, 980, 0, 3500, 3500, 5500, 3500), (1100, 950, 980, 0, 11500, 11500, 14900, 11500),
        (1100, 950, 980, 0, 11500, 11500, 14900, 11500), (1100, 950, 980, 0, 11500, 11500, 14900, 11500)],
    "Ferry-RoPax": [
        (260, 250, 170, 0, 105, 105, 105, 105), (260, 250, 170, 0, 330, 330, 330, 330),
        (260, 250, 170, 0, 670, 670, 670, 670), (390, 380, 260, 0, 1100, 1100, 1100, 1100),
        (390, 380, 260, 0, 1950, 1950, 1950, 1950)],
    "Refrigerated bulk": [
        (270, 270, 270, 0, 520, 570, 560, 570), (270, 270, 270, 0, 1100, 1200, 1150, 1200),
        (270, 270, 270, 0, 1500, 1650, 1600, 1650), (270, 270, 270, 0, 2850, 3100, 3000, 3100)],
    "Ro-Ro": [
        (260, 250, 170, 0, 750, 430, 1300, 430), (260, 250, 170, 0, 1100, 680, 2100, 680),
        (390, 380, 260, 0, 1200, 950, 2700, 950), (390, 380, 260, 0, 1200, 950, 2700, 950)],
    "Vehicle": [
        (310, 300, 250, 0, 800, 500, 1100, 500), (310, 300, 250, 0, 850, 550, 1400, 510),
        (310, 300, 250, 0, 850, 550, 1400, 510)],
    "Yacht": [(0, 0, 0, 0, 130, 130, 130, 130)],
    "Service - tug": [(0, 0, 0, 0, 100, 80, 210, 80)],
    "Miscellaneous - fishing": [(0, 0, 0, 0, 200, 200, 200, 200)],
    "Offshore": [(0, 0, 0, 0, 320, 320, 320, 320)],
    "Service - other": [(0, 0, 0, 0, 220, 220, 220, 220)],
    "Miscellaneous - other": [(110, 110, 90, 0, 150, 150, 430, 410)],
}
MODES = ("berth", "anchored", "manoeuvring", "sea")


ETA_F = 0.917
ETA_W_DEFAULT = 0.867
ETA_W = {
    "Bulk carrier": [0.909, 0.867, 0.867, 0.867, 0.867, 0.867],
    "Chemical tanker": [0.909, 0.909, 0.867, 0.867, 0.867],
    "Container": [0.909] + [0.867] * 8,
    "General cargo": [0.909, 0.909, 0.867, 0.867],
    "Liquefied gas tanker": [0.867] * 4,
    "Oil tanker": [0.909, 0.909] + [0.867] * 6,
    "Other liquids tankers": [0.867, 0.867],
    "Ferry-pax only": [0.909] * 4,
    "Cruise": [0.909] + [0.867] * 5,
    "Ferry-RoPax": [0.909] * 5,
    "Refrigerated bulk": [0.867] * 4,
    "Ro-Ro": [0.909, 0.867, 0.867, 0.867],
    "Vehicle": [0.867] * 3,
    "Yacht": [0.867], "Service - tug": [0.909], "Miscellaneous - fishing": [0.909],
}


DELTA_W = {("Container", 7): 0.75, ("Container", 8): 0.75}
DELTA_W_CRUISE = 0.70


DRAUGHT_EXP = 0.66
SPEED_EXP = 3.0


SOG_MAX_FACTOR = 1.5
LOAD_CAP = 0.98
LOAD_MIN = 0.07


AE_TREE_OFF_KW = 150.0
AE_TREE_SMALL_KW = 500.0
AE_TREE_SMALL_FRAC = 0.05


SOG_BERTH = 1.0
SOG_ANCHOR = 3.0
SOG_MANOEUVRE = 5.0
LOAD_CRUISE = 0.65
PORT_NEAR_NM = 1.0
PORT_MID_NM = 5.0
COAST_NEAR_NM = 5.0
TANKER_CLASSES = {"Chemical tanker", "Liquefied gas tanker", "Oil tanker", "Other liquids tankers"}


SFC_BASE = {
    ("SSD", "HFO"): (205, 185, 175), ("SSD", "MDO"): (190, 175, 165),
    ("MSD", "HFO"): (215, 195, 185), ("MSD", "MDO"): (200, 185, 175),
    ("HSD", "HFO"): (225, 205, 195), ("HSD", "MDO"): (210, 190, 185),
    ("LNG-Otto-MS", "LNG"): (173, 173, 156),
    ("LNG-Otto-SS", "LNG"): (148, 148, 148),
    ("ST", "HFO"): (340, 340, 340), ("ST", "MDO"): (320, 320, 320), ("ST", "LNG"): (285, 285, 285),
    ("AUX", "HFO"): (225, 205, 195), ("AUX", "MDO"): (210, 190, 185), ("AUX", "LNG"): (173, 173, 156),
    ("BOILER", "HFO"): (340, 340, 340), ("BOILER", "MDO"): (320, 320, 320), ("BOILER", "LNG"): (285, 285, 285),
}
PILOT_MDO_G_PER_KWH = {"LNG-Otto-SS": 0.8}

def year_bin(year):
    y = np.asarray(year, dtype=float)
    return np.where(y < 1984, 0, np.where(y <= 2000, 1, 2))


def load_correction(load):
    L = np.asarray(load, dtype=float)
    return 0.455 * L ** 2 - 0.710 * L + 1.280


CF_CO2 = {"HFO": 3.114, "LSHFO": 3.114, "MDO": 3.206, "LNG": 2.750, "MeOH": 1.375}


ECA_MDO_FROM_YEAR = 2015
