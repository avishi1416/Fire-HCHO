# Progress

Plan: `FireHCHO_Project_Reference.pdf` (final). Branch: `firehcho-build`.

## Stages

- [x] 1. Extract sets A, B and C
- [x] 2. Objective 2: HCHO maps, hotspots, fires, wind, late-fire check
- [x] 3. Objective 1: features, models, scores, AQI maps
- [x] 4. App and REPORT.md
- [x] 5. Added at the owner's request: India screen, 2026 maps, monthly updates, live view

## Decisions

| Decision | Why | If wrong |
|---|---|---|
| Monthly files are Feather, not Parquet | Windows Application Control blocks the Parquet module of pyarrow, and fastparquet. Feather holds the same table | Convert with one line on another computer |
| GRU trains in `notebooks/gru_colab.ipynb` | Windows blocks PyTorch. The plan names this fallback | None |
| Random Forest is bagged from `sklearn.tree` | Windows blocks `sklearn.ensemble`. The method and settings are the plan's | Small random differences |
| Grid cells are centred on multiples of 0.25° | This is the native ERA5 grid | None |
| The grid box is 66–100°E, 6.5–37.5°N | Fires in Pakistan and Myanmar can be within 300 km of India | None |
| India outline and states come from FAO GAUL 2015 | The plan names no boundary. It is used only as a mask and for region names | Border cells change |
| Fires are nominal and high confidence pixels | Same idea as the GK2A README, which recommends flags 2 and 3 | Low-confidence fires are left out |
| Fires in a place's own cell score exp(-0.1)/pi each | The wind angle is undefined there, so the average over all directions is used | Local fires weigh more or less |
| Upwind score is missing if under half of the upwind area was observed | Missing data is not zero | Fewer days have a score |
| Wind direction enters the models as sine and cosine | 359° and 1° must be close, and must average correctly | None |
| No averages of month and day of year | They carry no information | None |
| All models are tested on 7 January onwards | The GRU needs seven days, and every model must have the same rows | None |
| GK2A days with no record at all are missing, not zero | It may be an outage | A few quiet days are lost |
| Live HCHO uses the final Sentinel-5P product, mean of ten days | The near-real-time product was only 1 to 2 days ahead on Earth Engine, and one product keeps the live and monthly maps comparable | Live HCHO is a day or two older |
| Live AQI is CAMS at whole degrees | Keeps one page load near 450 of Open-Meteo's 600 free requests a minute | Small hotspots are smoothed; a chosen city gets its own value |

## Log

- One month of set A (November 2025) cost 4.58 EECU-hours: `outputs/extract_cost.txt`.
- Set B months timed out as single requests, so each is fetched in 5-day pieces of sums and counts, which add up to the exact mean.
- Objective 1 was finished before Objective 2, because set A was complete first.
- The GRU was trained on Colab by the project owner. Its 167,530 predictions match the station table with none missing.
- XGBoost, Random Forest and the GRU have nearly the same AQI error (`outputs/scores.csv`), so XGBoost still makes the maps, as the plan says.
- Objective 2 finished. The late-fire idea is not supported, and is reported as such.
- The app was opened in a browser: all four pages draw, with no requests outside this computer.
- A bias correction for AQI was tested after the main run. It cut the bias from -23.6 to -6.0 but raised the MAE by 1.3 points, over the limit of 1 set beforehand, so the maps are unchanged.
- January 2026 cost 4.00 EECU-hours. Ten days of live HCHO cost 0.07.
- The mapping code gives exactly the same monthly AQI for 2025 as the original run.
- Random split against unseen regions, AQI R²: 0.60 against 0.24 (`src/split_check.py`).
- The Windows task "FireHCHO update" now runs every day at 11:00.
- The India screen is public at https://avishi1416.github.io/Fire-HCHO/. The daily task also updates it.
