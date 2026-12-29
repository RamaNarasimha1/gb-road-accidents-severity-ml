# Great Britain Road Accidents (2021–2025) — Accident Severity Prediction

## Overview

`gb_road_accidents_2021_2025.csv` is a collision-level dataset of police-reported personal-injury road collisions on public roads in Great Britain from **2021 to 2025**, compiled from the final validated UK Department for Transport (DfT) **STATS19** records for those five calendar years.

- **Each row** represents one collision (**513,801 rows** × **35 columns**, 123.88 MB / 129,895,962 bytes, UTF-8 CSV).
- Pre-aggregated vehicle counts (**937,265 vehicles**) and casualty counts (**652,821 casualties**) are joined onto each collision without duplicating rows.
- Categorical codes are decoded using the official **2025 DfT STATS19 data guide**, and genuine missing values are left blank rather than imputed.
- **ML Project Goal:** Predict `collision_severity` (`Fatal`, `Serious`, or `Slight`) using only legitimate pre-collision / collision-context features while strictly avoiding post-event and reporting-system leakage.

---

## Source Attribution and Licensing

- **Dataset (Kaggle):** [Half a Million Road Accidents](https://www.kaggle.com/datasets/zehrakamaci/great-britain-road-accidents-2021-2025) by Zehra Kamaci (Version 2)
- **Publisher:** UK Department for Transport (DfT), Road Safety Statistics
- **Official source page:** [Road safety open data (GOV.UK)](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data) (page last updated 26 November 2026)
- **Source files used ("Latest 5 years of data" and 2025 Data Guide):**
  - `dft-road-casualty-statistics-collision-last-5-years.csv`
  - `dft-road-casualty-statistics-vehicle-last-5-years.csv`
  - `dft-road-casualty-statistics-casualty-last-5-years.csv`
  - `dft-road-casualty-statistics-road-safety-open-dataset-data-guide-2025.xlsx` (`2024_code_list` sheet)
- **Licence:** [Open Government Licence v3.0 (OGL v3.0)](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/) (Crown copyright, Department for Transport). Attribution is required when sharing or reusing this data.

---

## Coverage and Dimensions

- **Geographic scope:** Great Britain (England, Scotland, and Wales). Northern Ireland is not part of STATS19.
- **Temporal coverage:** `2021-01-01` to `2025-12-31` (final validated annual data only; provisional 2026 figures are excluded).
- **Dimensions:** `513,801` rows × `35` columns (`129,895,962` bytes / `123.88 MB`).

### Collisions by Year

| Year | Collisions |
| ---: | ---: |
| 2021 | 101,087 |
| 2022 | 106,004 |
| 2023 | 104,258 |
| 2024 | 100,927 |
| 2025 | 101,525 |
| **Total** | **513,801** |

---

## Processing Summary

The dataset is built reproducibly by `build_dataset.py`:

1. **Separate pre-aggregation:** The raw Vehicles table (`937,265` rows) and Casualties table (`652,821` rows) are aggregated separately by `collision_index` before joining. They are never joined directly to each other, avoiding duplicate rows.
2. **One-to-one collision join:** Vehicle and casualty counts are left-joined onto the Collisions table (`513,801` rows) using `collision_index`.
3. **Decoding and calendar fields:** Coded categories are decoded from the `2024_code_list` sheet in the 2025 data guide. ISO `date` (`YYYY-MM-DD`), `year`, `month`, `weekday`, and `hour` are extracted from `date` and `time`. For `8,498` collisions where `junction_detail_historic` is `99` and harmonised `junction_detail` is `-1`, `junction_detail` is restored to code `99` (`"unknown (self reported)"`) to match the official `2011_to_2024_conversion` sheet. No other missing values are filled in.
4. **No imputation:** Missing tokens (`-1`, `NULL`, empty strings, and out-of-range/unknown speed limits `-1` and `99`) become empty CSV cells (`""`). Explicit guide labels such as `"Unknown"`, `"unknown (self reported)"`, `"Darkness - lighting unknown"`, and `"Unallocated"` are kept as they appear in the source. All `217,897` blank `junction_control` entries are kept blank rather than assuming they are all `"not applicable"`.
5. **Column selection:** Duplicate calendar/reference columns, OSGR easting and northing coordinates, historic fields such as `junction_detail_historic`, and person-level driver/casualty tables are omitted to keep one compact row per collision.

---

## Column Definitions (35 Columns)

| Column | Type | Description |
| --- | --- | --- |
| `collision_index` | string | Unique collision identifier combining year and police force reference number. |
| `date` | date | Collision date in `YYYY-MM-DD` format, converted from `DD/MM/YYYY`. |
| `time` | string | Reported collision time on the 24-hour clock (`HH:MM`). |
| `year` | integer | Calendar year (2021 to 2025), matching `collision_year`. |
| `month` | integer | Calendar month (1 to 12). |
| `weekday` | string | Day name (Monday to Sunday), matching decoded `day_of_week`. |
| `hour` | integer | Hour of the day (0 to 23) parsed from `time`. |
| `latitude` | number | WGS84 latitude; blank if missing (53 missing, 0.010%). |
| `longitude` | number | WGS84 longitude; blank if missing (53 missing, 0.010%). |
| `local_authority_ons_district` | string | ONS code for the local authority district (e.g., `E06000001`). |
| `collision_severity` | string | **Target variable.** Decoded severity (`Fatal`, `Serious`, or `Slight`), based on the most severely injured casualty. |
| `collision_injury_based` | string | Reporting system used (`Based on Injury code reporting` or `Based on severity reporting`). **Exclude from severity prediction.** |
| `speed_limit` | integer | Posted speed limit in mph (20, 30, 40, 50, 60, or 70); `-1` and `99` set to blank (3 missing, 0.001%). |
| `road_type` | string | Decoded road layout (`Single carriageway`, `Dual carriageway`, `Roundabout`, `One way street`, `Slip road`, `One way street/Slip road`, or `Unknown`). |
| `junction_detail` | string | Decoded junction type under the 2024 STATS19 rules (11,484 blank, 2.235%; 9,927 `unknown (self reported)`, including 8,498 restored from historic code 99). Legacy roundabouts and slip roads map to `Not at junction or within 20 metres`. |
| `junction_control` | string | Decoded junction traffic control (217,897 blank, 42.409%, kept blank without assuming not applicable; 11,210 `unknown (self reported)`). |
| `weather_conditions` | string | Decoded weather conditions (12 missing, 0.002%; 14,566 `Unknown`). |
| `light_conditions` | string | Decoded lighting conditions (34 missing, 0.007%; 8,596 `Darkness - lighting unknown`). |
| `road_surface_conditions` | string | Decoded road surface state (3,527 missing, 0.686%; 6,721 `unknown (self reported)`). |
| `urban_or_rural_area` | string | Decoded ONS urban or rural area class (8 missing, 0.002%; 50 `Unallocated`). |
| `number_of_vehicles` | integer | Total vehicles involved as recorded in the Collisions table. |
| `number_of_casualties` | integer | Total casualties injured as recorded in the Collisions table. **Post-event outcome; exclude when predicting `collision_severity`.** |
| `vehicles_car` | integer | Count of cars (`vehicle_type` 9) involved in the collision. |
| `vehicles_taxi` | integer | Count of taxis or private hire cars (`vehicle_type` 8) involved in the collision. |
| `vehicles_motorcycle` | integer | Count of motorcycles across all engine sizes, electric motorcycles, and unknown cc (`vehicle_type` 2, 3, 4, 5, 23, 97). |
| `vehicles_pedal_cycle` | integer | Count of pedal cycles (`vehicle_type` 1) involved in the collision. |
| `vehicles_van_lgv` | integer | Count of vans and light goods vehicles up to 3.5 tonnes (`vehicle_type` 19). |
| `vehicles_hgv` | integer | Count of confirmed heavy goods vehicles over 3.5 tonnes (`vehicle_type` 20 and 21 only: 17,293 total across 2021–2025; 3,517 in 2025). Code 98 (unknown weight) is placed in `vehicles_other`. |
| `vehicles_bus_coach` | integer | Count of minibuses (8–16 seats) and buses/coaches (17+ seats) (`vehicle_type` 10 and 11). |
| `vehicles_other` | integer | Count of ridden horses, agricultural vehicles, trams, mobility scooters, personal powered transporters, other vehicles, and goods vehicles of unknown weight (codes 16, 17, 18, 22, 33, 90, 98; includes 3,920 code 98 vehicles across 3,867 collisions). |
| `vehicles_unknown_type` | integer | Count of vehicles coded `99` (unknown, self-reported), `-1`, or missing in `vehicle_type`. **Caution: indirect severity proxy.** |
| `casualties_fatal` | integer | Count of fatally injured casualties (`casualty_severity` 1). **Direct target leakage; exclude.** |
| `casualties_serious` | integer | Count of seriously injured casualties (`casualty_severity` 2). **Direct target leakage; exclude.** |
| `casualties_slight` | integer | Count of slightly injured casualties (`casualty_severity` 3). **Direct target leakage; exclude.** |
| `casualties_pedestrian` | integer | Count of pedestrian casualties (`casualty_class` 3). **Post-event outcome leakage; exclude.** |

---

## Validation Results

All checks run when generating the CSV passed with **zero mismatches**:

- **Primary key uniqueness:** `513,801` unique `collision_index` values (0 duplicates).
- **Merge cardinality:** Exact 1:1 match (`513,801` output rows = `513,801` collision rows).
- **Unmatched records:** 0 collisions without vehicles, 0 vehicles without collisions, 0 collisions without casualties, and 0 casualties without collisions.
- **Vehicle count check:** `number_of_vehicles == raw vehicle row count == sum(9 vehicle category columns)` across all `513,801` collisions (0 mismatches).
- **Casualty count check:** `number_of_casualties == raw casualty row count == casualties_fatal + casualties_serious + casualties_slight` across all `513,801` collisions (0 mismatches).
- **Internal consistency:** 0 mismatches between derived `year` and `collision_year`, 0 mismatches between derived `weekday` and decoded `day_of_week`, and 0 mismatches between `collision_severity` and the most severe casualty (`Fatal` if `casualties_fatal > 0`, else `Serious` if `casualties_serious > 0`, else `Slight`).

---

## Junction Comparability and Missingness in `junction_control`

- `junction_detail = 0` does **not** guarantee that no junction was present. Under DfT's official `2011_to_2024_conversion` mapping from the older STATS19 specification to the 2024 harmonised schema:
  - `27,734` roundabouts (`junction_detail_historic = 1`)
  - `5,560` mini-roundabouts (`2`)
  - `4,431` slip roads (`5`)
  - Total: **`37,725` collisions** mapped to `"Not at junction or within 20 metres"`.
  - When comparing junction and non-junction collisions, also inspect `road_type`, which still preserves `Roundabout` and `Slip road`.
- **Raw source discrepancy in unknown junction codes:** `8,498` collisions had `junction_detail_historic = 99` (`Unknown (self rep only)`) alongside harmonised `junction_detail = -1`. `build_dataset.py` restores those to code `99` (`"unknown (self reported)"`), leaving `11,484` blank (`2.235%`) and `9,927` `"unknown (self reported)"` (`1.932%`) rows.
- **Blank `junction_control` entries (`217,897` rows, `42.409%`, coded `-1` in raw data):** Kept blank without assuming `"not applicable"`. Breakdown:
  - `213,958` where `junction_detail` is `"Not at junction or within 20 metres"` (includes converted roundabouts and slip roads)
  - `3,449` at coded junctions (`1,397` T or staggered, `1,053` Other junction, `666` Using private drive or entrance, `259` Crossroads, `74` Junction with more than four arms)
  - `436` with blank `junction_detail`
  - `54` with `"unknown (self reported)"` `junction_detail`

---

## Input Provenance and Reproducibility

`build_dataset.py` verifies exact byte size, SHA-256 hash, and row count of all four source files before building the CSV:

| Input Role | Filename | Official Source URL | Retrieved (UTC) | Size (Bytes) | Expected Rows | SHA-256 |
| --- | --- | --- | --- | ---: | ---: | --- |
| Collisions | `dft-road-casualty-statistics-collision-last-5-years.csv` | https://data.dft.gov.uk/road-accidents-safety-data/dft-road-casualty-statistics-collision-last-5-years.csv | `2026-12-04T12:30:07Z` | 97,669,586 | 513,801 | `06a03c0e5504175e23ed98e3e0b4767ac61d396c073405a1bddab9339c18f948` |
| Vehicles | `dft-road-casualty-statistics-vehicle-last-5-years.csv` | https://data.dft.gov.uk/road-accidents-safety-data/dft-road-casualty-statistics-vehicle-last-5-years.csv | `2026-12-04T12:30:18Z` | 103,660,310 | 937,265 | `b0083814281551edc26f25ea78c27b6264ebca9acd3167685b539fa94dcf93ab` |
| Casualties | `dft-road-casualty-statistics-casualty-last-5-years.csv` | https://data.dft.gov.uk/road-accidents-safety-data/dft-road-casualty-statistics-casualty-last-5-years.csv | `2026-12-04T12:30:25Z` | 53,685,509 | 652,821 | `870be5a934ae10baf5c52163d59eccba0ab2f40327ffa6b2bd354d2e7ee6b108` |
| Data Guide | `dft-road-casualty-statistics-road-safety-open-dataset-data-guide-2025.xlsx` | https://assets.publishing.service.gov.uk/media/6ab2a71d997a4b2950cced58/dft-road-casualty-statistics-road-safety-open-dataset-data-guide-2025.xlsx | `2026-12-04T12:30:25Z` | 85,112 | N/A | `51b08606ef3dad1ae5d4c8726241b022fc8e4bbdc910ef0e5cc2fb92b054fc12` |

**Exact reproduction command:**

```bash
python3 projects/gb_road_accidents_2021_2025/build_dataset.py \
  --raw-dir ~/KaggleData/gb_road_accidents_2021_2025/raw \
  --output projects/gb_road_accidents_2021_2025/gb_road_accidents_2021_2025.csv
```

> **Snapshot provenance limitation:** GOV.UK and `data.dft.gov.uk` do not provide dated, immutable snapshot URLs for the three STATS19 CSV files. Both the `last-5-years` and per-year 2021–2025 endpoints are updated in place when DfT publishes new annual releases or revisions (e.g., the November 2026 `age_of_vehicle` fix to 2025 data). Only the 2025 Data Guide is served from a content-addressed GOV.UK media path (`Last-Modified: Tue, 22 Sep 2026 16:04:45 GMT`). Exact reproduction depends on retaining raw files matching the SHA-256 hashes above.

---

## Severity-Reporting Changes (Trend and Cross-Force Comparisons)

Between 2021 and 2025, UK police forces transitioned from officer-assessed severity reporting to injury-based reporting systems (such as **CRASH** and **COPA**), where officers record specific injuries and severity is assigned automatically. Injury-based systems tend to classify more non-fatal casualties as **Serious** rather than **Slight**.

| Year | Total Collisions | Fatal | Serious | Slight | Injury-Based Reporting | Severity-Based Reporting | Injury-Based Share |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021 | 101,087 | 1,474 | 21,284 | 78,329 | 50,158 | 50,929 | 49.62% |
| 2022 | 106,004 | 1,602 | 23,333 | 81,069 | 55,729 | 50,275 | 52.57% |
| 2023 | 104,258 | 1,522 | 23,438 | 79,298 | 56,017 | 48,241 | 53.73% |
| 2024 | 100,927 | 1,502 | 23,567 | 75,858 | 59,297 | 41,630 | 58.75% |
| 2025 | 101,525 | 1,453 | 25,191 | 74,881 | 87,848 | 13,677 | 86.53% |

**Implication:** Higher `Serious` counts (21,284 → 25,191) and lower `Slight` counts partly reflect this recording-system shift rather than changes in underlying road risk. For severity-adjusted trends, refer to DfT's [Severity Adjustment Guide](https://www.gov.uk/government/publications/guide-to-severity-adjustments-for-reported-road-casualty-statistics) and the continuous adjustment probability columns (`collision_adjusted_severity_serious` and `collision_adjusted_severity_slight`) in the raw source files.

---

## Target Leakage Warning (Severity Prediction)

When predicting `collision_severity` (or Fatal/Serious vs. Slight), **exclude all outcome-derived and reporting-system features**:

- `casualties_fatal`, `casualties_serious`, `casualties_slight` — **Direct leakage.** `collision_severity` equals the most severe casualty in each collision (0 mismatches).
- `number_of_casualties`, `casualties_pedestrian` — **Post-event outcome leakage.** Known only after the collision and strongly tied to severity.
- `collision_injury_based` — **Reporting-system indicator.** Reflects which police recording system was used, directly affecting Serious vs. Slight classification rather than pre-collision risk.
- `vehicles_unknown_type` and `"unknown (self reported)"` values — **Indirect severity proxies.** Police usually attend fatal/serious collisions, while minor collisions are more frequently self-reported. (Evaluate models both with and without `"unknown (self reported)"` handling to measure sensitivity.)

---

## Key Limitations

- **Police-reported personal-injury collisions only:** Damage-only and unreported injury collisions are excluded from STATS19.
- **Self-reporting differences:** Collisions reported later by the public (online or at a station) have higher shares of `"unknown (self reported)"` and missing road/weather fields than police-attended collisions.
- **2024 schema harmonisation:** The 2024 STATS19 update unified fields like `junction_detail` and remapped older categories, so minor boundary differences may remain in earlier years.
- **Source revisions:** DfT corrected earlier 2025 `age_of_vehicle` omissions in November 2026 in the raw Vehicle file; vehicle age is not included in this collision-level table.

---

## ML Project Plan & Final Results: Crash Severity Risk Ranking / Triage

### Scripts & Outputs
- **`01_eda.py`** — EDA strictly on `2021–2024` (`412,276` rows); charts saved to `outputs/eda/`
- **`02_split_and_baseline.py`** — Leakage-free time-based split baseline (`LogisticRegression`)
- **`03_model_comparison.py`** — Probabilistic hot-deck imputation + 4-model comparison (`LogReg`, `LightGBM`, `XGBoost`, `CatBoost`) strictly on `2021–2023 → 2024`
- **`04_fe_and_tune_lgbm.py`** — Domain feature engineering + LightGBM hyperparameter tuning + district ablation (`2021–2023 → 2024`)
- **`05_final_2025_risk_ranking.py`** — Final tuned LightGBM refit on all `2021–2024`, evaluated **once** on untouched `2025` (`101,525` rows); charts saved to `outputs/final/`
- **`06_fatal_auc_tune_ensemble.py`** — Dedicated binary `is_fatal` hyperparameter tuning + 4-model ensemble (`LightGBM` + `XGBoost` + `CatBoost` + `LogReg`) with `+lat/lon` ablation

### Data Handling Strategy (Zero Leakage)
- **Dropped:** `collision_index`, `date`, `time`, `latitude`, `longitude`, `collision_injury_based`, `vehicles_unknown_type`, and all 5 casualty outcome columns (`number_of_casualties`, `casualties_fatal`, `casualties_serious`, `casualties_slight`, `casualties_pedestrian`).
- **Imputation (fit on train only, raw CSV untouched):**
  - Explicit `'Missing'` kept for MNAR columns (`junction_control`, `junction_detail`, `road_surface_conditions`) because missingness itself has distinct severity profiles.
  - **Probabilistic hot-deck imputation** (`P(col | road_type, speed_limit, urban_or_rural_area)`) for low-missing columns (`speed_limit`, `urban_or_rural_area`, `light_conditions`, `weather_conditions`).

### Final Untouched `2025` Holdout Results (`101,525` Collisions)
- **Tuned class multipliers** (selected strictly on `2024` val): `(1.0, 2.2, 8.0)`
- **ROC-AUC:** `Fatal` = **`0.8015`** · `Macro (OvR)` = **`0.7192`** · `KSI (F+Se)` = **`0.6842`** · `Serious` = `0.6719` · `Slight` = `0.6842`
- **Classification:** Raw argmax → Acc `0.7445` / Macro F1 `0.3379` · Tuned multipliers → Acc `0.7015` / Macro F1 **`0.4303`**

#### Risk Ranking / Triage — Fatal Collisions (`2025`)
| Top K% Collisions | Collisions | Captured | Capture% | Lift | Precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| Top 5% | 5,076 | 396 / 1,453 | **27.3%** | **5.45×** | 7.80% |
| Top 10% | 10,152 | 634 / 1,453 | **43.6%** | **4.36×** | 6.25% |
| Top 20% | 20,305 | 912 / 1,453 | **62.8%** | **3.14×** | 4.49% |
| Top 30% | 30,458 | 1,087 / 1,453 | **74.8%** | **2.49×** | 3.57% |
| Top 50% | 50,762 | 1,296 / 1,453 | **89.2%** | **1.78×** | 2.55% |

#### Risk Ranking / Triage — KSI (`Fatal + Serious`, `2025`)
| Top K% Collisions | Collisions | Captured | Capture% | Lift | Precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| Top 5% | 5,076 | 3,037 / 26,644 | 11.4% | **2.28×** | **59.83%** |
| Top 10% | 10,152 | 5,414 / 26,644 | 20.3% | **2.03×** | 53.33% |
| Top 20% | 20,305 | 9,408 / 26,644 | 35.3% | **1.77×** | 46.33% |
| Top 30% | 30,458 | 12,736 / 26,644 | 47.8% | **1.59×** | 41.81% |
| Top 50% | 50,762 | 18,283 / 26,644 | 68.6% | **1.37×** | 36.02% |

### Final Binary `is_fatal` Ensemble Results (`06_fatal_auc_tune_ensemble.py`)
Tuned strictly on `2021–2023 → 2024` (weights: `XGB` `0.551` · `LGBM` `0.300` · `CatBoost` `0.093` · `LogReg` `0.056`), then refit on all `2021–2024` and evaluated on untouched **`2025`**:

| Model (`2025` Holdout) | Fatal AUC | PR-AUC | Top 10% Capture (Lift) | Top 20% Capture (Lift) |
| --- | ---: | ---: | ---: | ---: |
| `LGBM_reg_63` | 0.7968 | 0.0699 | 43.1% (4.31×) | 62.3% (3.11×) |
| `XGB_binary` | 0.8070 | 0.0742 | 44.8% (4.48×) | 63.3% (3.17×) |
| `CatBoost_binary` | 0.8031 | 0.0731 | 44.9% (4.49×) | 63.5% (3.17×) |
| `LogReg_binary` | 0.7911 | 0.0651 | 41.3% (4.13×) | 59.7% (2.99×) |
| **ENSEMBLE (prob avg)** | **`0.8079`** | 0.0758 | **`45.6% (4.56×)`** | **`64.3% (3.22×)`** |
| **ENSEMBLE (rank avg)** | 0.8078 | **`0.0770`** | 45.5% (4.55×) | 64.2% (3.21×) |

> **Note:** `gb_road_accidents_2021_2025.csv` (129.9 MB) is excluded via `.gitignore` because it exceeds GitHub's 100 MB file limit. Download it from the Kaggle link at the top of this README and place it in the project root to reproduce all scripts.

> **Why not 90% accuracy?** Without unobserved pre-crash physics/human telemetry (impact speed, seatbelt use, alcohol, driver/casualty age, collision angle), the clean leakage-free ceiling on this collision-level table is ~`0.72` Macro AUC (`0.808` Fatal AUC). Framing the model as a **Risk Ranking / Triage score** turns that into strong, honest, actionable value.
