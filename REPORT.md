# FireHCHO: surface AQI and HCHO hotspots over India

ISRO Bharatiya Antariksh Hackathon 2026, Problem Statement 3.

## Main results

1. **Surface AQI can be estimated from satellite and weather data, with moderate accuracy.** In regions the models never saw, XGBoost has a mean absolute error (MAE) of 40.0 AQI points and R 0.59. A monthly-mean baseline has 48.1 and 0.35.
2. **The three models are effectively tied.** Random Forest has an AQI error of 40.1 and the GRU with attention 39.9. XGBoost makes the maps.
3. **The maps understate severe pollution.** XGBoost predicts 24 AQI points too low on average.
4. **The largest HCHO hotspot in October–November covers Punjab, Haryana, Delhi and western Uttar Pradesh.** It has 28 times as many VIIRS fires per cell as cells outside the high-HCHO group. In March–May the largest hotspots are in Odisha–Chhattisgarh and eastern Maharashtra.
5. **HCHO is higher where there are more fires, and where more fires lie upwind,** after controlling for temperature. The links are weak to moderate.
6. **The project's new idea is not supported.** HCHO over Punjab and Haryana does not follow the previous afternoon's GK2A fires better than same-day MODIS or VIIRS fires. It follows them less well.

7. **Honest testing matters here.** With days split at random, XGBoost's AQI R² is 0.60. On regions it never saw, it is 0.24.

## Data and method

Everything uses one 0.25° grid (about 25 km), extracted from Google Earth Engine. Each value is the mean of valid native pixels, after each product's recommended quality filter.

| Set | Period and area | Contents |
|---|---|---|
| A | Every day of 2025, all India | Sentinel-5P NO₂, SO₂, CO, O₃ and HCHO, MODIS AOD, MODIS and VIIRS fires, ERA5 weather |
| B | March–May and October–November, 2019–2025, all India, monthly | HCHO, fires, temperature, wind |
| C | October–November, 2019–2025, Punjab and Haryana, daily | HCHO, fires, temperature, wind |

Some days have no data at all for one product. In 2025 these are 16 days of MODIS fires, 10 of NO₂ and 9 of O₃. They are kept as missing, never as zero (`outputs/missing_days.csv`, `outputs/coverage.csv`).

**Ground data.** The CPCB file has 552 stations. The cleaning rule dropped 85: 61 had fewer than 150 days of PM2.5, and 24 disagreed with their neighbours. That leaves 467 stations in 72 regions of 2°, with 160,881 station-days of AQI (`outputs/station_table.txt`). Every dropped station is listed in `outputs/dropped_stations.csv`. Haryana lost 23 stations, more than any other state.

**Models.** All models predict log(1 + concentration) of six pollutants, and AQI is then calculated with the CPCB formula. They are tested on five folds made of whole 2° regions, so no test region is ever seen in training. The two tree models also get 3-day and 7-day averages of the inputs, and the GRU reads the last seven days.

## Objective 1: surface AQI

### Scores on unseen regions

| Model | AQI R | AQI MAE | AQI RMSE | PM2.5 R | PM2.5 MAE (µg/m³) |
|---|---|---|---|---|---|
| Baseline, monthly mean | 0.35 | 48.1 | 73.4 | 0.40 | 23.0 |
| **XGBoost** (used for the maps) | 0.59 | 40.0 | 67.0 | 0.58 | 19.0 |
| Random Forest | 0.59 | 40.1 | 67.9 | 0.58 | 19.0 |
| GRU + attention | 0.61 | 39.9 | 66.3 | 0.60 | 18.9 |

XGBoost for each pollutant:

| Pollutant | R | MAE | RMSE | Baseline MAE |
|---|---|---|---|---|
| PM2.5 (µg/m³) | 0.58 | 19.0 | 35.4 | 23.0 |
| PM10 (µg/m³) | 0.63 | 37.4 | 60.7 | 46.5 |
| NO₂ (µg/m³) | 0.39 | 12.8 | 20.6 | 14.7 |
| SO₂ (µg/m³), unreliable | 0.14 | 7.3 | 12.0 | 7.8 |
| CO (mg/m³) | 0.37 | 0.34 | 0.52 | 0.37 |
| O₃ (µg/m³) | 0.43 | 14.2 | 20.6 | 15.5 |

All scores are in `outputs/scores.csv`.

### Why the test uses unseen regions

A random split puts days from the same station in both training and testing, so the score looks better than it would be in a place with no monitor. The same XGBoost model, on the same station-days:

| Split | AQI R² | AQI R | AQI MAE | PM2.5 R² |
|---|---|---|---|---|
| Random days | 0.60 | 0.80 | 30.4 | 0.65 |
| Unseen 2° regions (used in this report) | 0.24 | 0.59 | 40.0 | 0.27 |

R² here is 1 minus squared error over variance, so it also counts the low bias. It is therefore lower than R squared (0.34). Source: `outputs/split_check.csv`.

This matters because most of India is far from a monitor: 86% of the 25 km squares are more than 25 km from any of the 467 stations used, 61% more than 50 km, and 25% more than 100 km.

- **Why XGBoost makes the maps.** The plan keeps XGBoost unless another model has a clearly lower AQI error. The GRU's is lower by 0.05 points, which is not clear. The brief suggests a deep learning model (CNN-LSTM). Here the deep learning model, a GRU with attention, does as well as XGBoost but not clearly better.
- **All three models predict too low,** by 24 to 25 AQI points on average. Training on log values favours typical days over extreme ones.
- **SO₂ could not be predicted** (R 0.12 to 0.17). It is not mapped alone.
- **High-pollution days are mostly missed.** XGBoost found 717 of 15,605 station-days with AQI above 200, and none of the 1,384 Severe ones (`outputs/high_aqi_days.csv`). The maps should not be used for health warnings.

### A correction that was tested and not used

To reduce the low bias, each XGBoost prediction was scaled by one factor per pollutant, learned only from regions inside the training data. The rule for using it was set before the result was known: at least halve the AQI bias, add no more than 1 point to the MAE, and do not worsen the RMSE.

| XGBoost | AQI bias | AQI MAE | AQI RMSE | AQI R | Above 200: found of 15,605 |
|---|---|---|---|---|---|
| As used for the maps | −23.6 | 40.0 | 67.0 | 0.59 | 717 |
| Corrected | −6.0 | 41.3 | 65.5 | 0.54 | 2,461 |

It passed on bias and RMSE but added 1.3 points to the MAE, so it was not used. It also predicted AQI above 200 on 7,218 station-days, about two in three of them wrongly, and still found no Severe day. The factors are in `outputs/bias_factors.csv`.

### Maps

There are 12 monthly maps (`outputs/aqi_2025-01.png` to `aqi_2025-12.png`) and one for a severe day. The median predicted AQI over India is highest in December (107) and lowest in August and July (43) (`outputs/aqi_monthly_summary.csv`).

![Mean predicted AQI, November 2025](outputs/aqi_2025-11.png)

The severe day is 12 November 2025, when the largest share of stations that month measured Severe: 9.3% of 450. The highest predicted value on the map that day is 394, just below the Severe band, so the map misses the worst places (`outputs/severe_day.csv`).

## Objective 2: HCHO hotspots

High cells are the top 5% of each season. DBSCAN groups them (eps 0.4°, minimum 4 cells). These settings were fixed before any comparison with fires.

### Hotspots and source regions

| Season | Hotspot | Cells | HCHO (µmol/m²) | VIIRS fires, compared with cells that are not high |
|---|---|---|---|---|
| October–November | Punjab, Haryana, Delhi, western Uttar Pradesh | 218 | 254 | 28 times |
| October–November | Bihar | 6 | 241 | 0.05 times |
| March–May | Odisha, Chhattisgarh, northern Andhra Pradesh | 141 | 272 | 1.6 times |
| March–May | Eastern Maharashtra, southern Chhattisgarh | 58 | 273 | 3.8 times |
| March–May | West Bengal | 6 | 272 | 0.1 times |
| March–May | Kerala | 4 | 267 | 0.2 times |
| March–May | Jharkhand–West Bengal border | 4 | 266 | 0.8 times |

Source: `outputs/hotspots.csv`.

![October–November hotspots](outputs/hcho_october-november.png)

![March–May hotspots](outputs/hcho_march-may.png)

- **Indo-Gangetic Plain:** the main source region in October–November, with 221 of its 749 cells in hotspots.
- **Central India:** 46 of 630 cells are in hotspots in March–May, all part of the two large ones above.
- **Northeast:** no hotspot, although it has the most VIIRS fires of any region in March–May (0.53 per cell per day). Its mean HCHO is 172 µmol/m², below the Indo-Gangetic Plain's 222.
- **Four small hotspots have fewer fires than their surroundings** (Bihar, West Bengal, Kerala, Jharkhand–West Bengal). Fires do not explain them. Other sources, such as cities, industry or plants, were not tested.

Regional values are in `outputs/region_summary.csv`.

### Link with fires

Spearman correlation of monthly HCHO with VIIRS fires, controlling for temperature, with a 95% interval:

| Region | March–May | October–November |
|---|---|---|
| All India | 0.37 (0.33 to 0.40) | 0.29 (0.26 to 0.30) |
| Indo-Gangetic Plain | 0.17 (0.12 to 0.23) | 0.28 (0.23 to 0.32) |
| Central India | 0.18 (0.07 to 0.27) | 0.34 (0.30 to 0.37) |
| Northeast | 0.46 (0.34 to 0.55) | 0.07 (0.03 to 0.09) |
| Eastern plateau | 0.39 (0.24 to 0.48) | 0.15 (0.12 to 0.19) |
| West | 0.46 (0.39 to 0.53) | 0.15 (0.11 to 0.18) |
| South | 0.19 (0.14 to 0.25) | 0.19 (0.11 to 0.25) |
| Himalaya | 0.21 (0.17 to 0.26) | 0.12 (0.07 to 0.17) |

MODIS gives similar values (`outputs/fire_correlation.csv`).

**A warning from the time series.** In the Indo-Gangetic Plain, November VIIRS fires fell from 1.05 per cell per day in 2021 to 0.05 in 2025, and MODIS fires from 1.28 to 0.34. HCHO did not fall: it was 233 µmol/m² in 2021 and 243 in 2025 (`outputs/region_series.csv`). Punjab alone shows the same over whole seasons (October–November mean, 2021 to 2025): VIIRS fires fell 97%, MODIS fires 79%, and HCHO rose 1%. Either the satellites now miss many fires, or much of the HCHO has other sources. These data cannot separate the two. The GK2A check below did not settle it.

### Transport by wind

Using daily 2025 data, HCHO is higher where the upwind fire score is higher:

| Upwind fire score | March–May HCHO (µmol/m²) | October–November HCHO (µmol/m²) |
|---|---|---|
| About none | 168 | 142 |
| Low third | 197 | 164 |
| Middle third | 219 | 176 |
| High third | 246 | 199 |

- **The link holds after controlling for temperature:** 0.30 in both seasons. In cells without fires of their own it is 0.26 in March–May and 0.29 in October–November.
- **Wind direction adds a modest amount.** With the wind reversed as a check, the correlations fall only to 0.23 and 0.22. Much of the link comes from being near fires, not from being downwind.
- **Transport is not shown everywhere.** In the northeast in March–May and the Himalaya in October–November, the reversed wind fits as well or better.

Sources: `outputs/transport.csv`, `outputs/transport_levels.csv`.

### Late-afternoon fires in Punjab and Haryana

Jethva (2026) reports that burning now peaks around and after 4 p.m., when MODIS and VIIRS have already passed. The idea tested here was that HCHO should therefore follow the previous afternoon's GK2A fires better than same-day MODIS or VIIRS fires.

Rank correlation with the HCHO left after removing temperature and each cell's usual level, 2019–2025, 321 days:

| Fires | Correlation | 95% interval |
|---|---|---|
| VIIRS, same day | 0.35 | 0.32 to 0.38 |
| MODIS, same day | 0.30 | 0.27 to 0.34 |
| VIIRS, day before | 0.36 | 0.33 to 0.39 |
| MODIS, day before | 0.31 | 0.28 to 0.34 |
| **GK2A 12:00–18:00, day before** | **0.17** | 0.13 to 0.21 |
| GK2A after 14:00, day before | 0.17 | 0.13 to 0.21 |
| GK2A after 14:00, same day (check) | 0.16 | 0.11 to 0.21 |

- **The idea is not supported.** Previous-day GK2A fires are weaker than same-day VIIRS by 0.18 (0.14 to 0.22). They are weaker than VIIRS in every year, although the 2025 difference is not clear.
- **The check also fails.** Same-day fires after 14:00 start after Sentinel-5P has passed, so they should show a clearly weaker link than the previous day's. The difference is 0.01 and could be zero. GK2A counts therefore seem to mark where and when the burning season is active, not the smoke of one afternoon.
- **What this does not prove.** GK2A pixels are about 4 km wide, its data are described as preliminary, and it does not record when cloud blocked the view. A real effect could be hidden by this.

Sources: `outputs/late_fire_check.csv`, `outputs/late_fire_placebo.csv`.

## 2026 maps, monthly updates and the live view

These were added after the plan, at the project owner's request.

**2026.** January to October 2026 are mapped with the models trained on 2025 (`src/update.py`). There are no CPCB readings for 2026 in this project, so **these maps have not been checked against measurements.** They look plausible: each month's AQI pattern correlates with the same month of 2025 at 0.79 to 0.94, and the national mean differs by at most 14 points (October). HCHO is lower than in 2025 in seven of the ten months, by up to 16% (January). The cause was not examined, and it could be a change in the satellite product.

**Later months and years.** The computer checks once a day. A month is mapped when every source covers it, or after 120 days without the late source, with a note on the screen. In December 2026 VIIRS fires were the slowest source, about eight weeks behind.

**Live view.**

- **AQI** is the last 24 hours from the CAMS global model (about 45 km), read at whole degrees through Open-Meteo and turned into India's AQI in the page. It is not this project's model and not a station reading, and it was not checked against CPCB stations.
- **HCHO** is the mean of the latest ten whole days of Sentinel-5P, the same product as the monthly maps. It cannot be truly live: the satellite passes once a day, cloud hides many places, and the data arrives about three days later. The faster near-real-time product was only one or two days ahead on Earth Engine, so it was not used.

## Limits

- Accuracy is lower far from monitors. Only scores from unseen regions are reported.
- The CPCB file holds daily averages, so the 8-hour rule for CO and O₃ could not be applied.
- Sentinel-5P passes once a day at about 13:30 and measures the whole air column, not only ground level.
- No INSAT-3D files were supplied, so MODIS AOD was used in place of the INSAT-3D AOD that the brief lists.
- GK2A fires cover only Punjab and Haryana, October–November.
- Correlation with fires does not prove that fires caused a hotspot.
- MODIS and VIIRS fire products also count other strong heat sources. Some isolated spots on the fire maps may be industrial sites.
- In the 2024 and 2025 seasons VIIRS counts far fewer fires than MODIS in the northwest. The upwind fire score uses VIIRS, so it may be too low there.
- Neighbouring cells are not independent. The intervals resample whole days or months, but they do not correct for similarity between nearby cells.

## Changes from the plan

- Files are saved as Feather, not Parquet, because Windows blocked the Parquet software. The contents are the same.
- Windows blocked PyTorch, so the GRU was trained on Google Colab, as the plan allows.
- Windows blocked scikit-learn's Random Forest, so the forest was built from scikit-learn's own decision trees with the settings in the plan.
- India's outline and states come from FAO GAUL 2015, because the plan names no source for them.

The remaining small decisions are in `PROGRESS.md`.

## Credits

CPCB, through the [AERO-INDIA repository](https://github.com/garlapatiharshita-jpg/AERO-INDIA), which has no licence, so its owner must be asked before publishing. Copernicus Sentinel-5P, ERA5 and CAMS. Open-Meteo.com (CC BY 4.0). NASA MODIS and VIIRS. FAO GAUL. Jethva, [GK2A fire data](https://doi.org/10.5281/zenodo.20084790) (CC BY 4.0).

- Jethva, H. (2026). Timing the Flames: Geostationary Satellite Detection of Diurnally Shifting Stubble Burning in Northwestern India. *Remote Sensing* 18(10), 1506. [doi:10.3390/rs18101506](https://doi.org/10.3390/rs18101506)
- Kawano, A. et al. (2025). Improved daily PM2.5 estimates in India reveal inequalities in recent enhancement of air quality. *Science Advances* 11(4), eadq1071. [doi:10.1126/sciadv.adq1071](https://doi.org/10.1126/sciadv.adq1071). It maps daily PM2.5 over India at 10 km with a two-stage machine learning model. Only the abstract, on PubMed, was read.
- Kumar, V. et al. (2020). Long-term MAX-DOAS measurements of NO₂, HCHO, and aerosols and evaluation of corresponding satellite data products over Mohali in the Indo-Gangetic Plain. *Atmospheric Chemistry and Physics* 20, 14183–14235. [doi:10.5194/acp-20-14183-2020](https://doi.org/10.5194/acp-20-14183-2020). It found the highest HCHO at Mohali during crop-burning periods, which agrees with the October–November hotspot here.
