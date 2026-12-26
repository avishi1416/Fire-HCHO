"""FireHCHO app. Reads only saved files in outputs/. The India screen also asks Open-Meteo for the
present AQI of a chosen city; everything else works offline.

  .venv\\Scripts\\python -m streamlit run app.py
"""
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

OUT = Path(__file__).resolve().parent / "outputs"
BLUE, ORANGE = "#257de0", "#f47230"
BLUES = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
ORANGES = ["#fdf0e8", "#f9b591", "#f47230", "#a8430f", "#5c2204"]
BANDS = ["Good", "Satisfactory", "Moderate", "Poor", "Very poor", "Severe"]  # CPCB names and colours
BAND_COLOURS = ["#00b050", "#92d050", "#ffff00", "#ff9900", "#ff0000", "#c00000"]
SOURCES = {"viirs": "VIIRS, same day", "modis": "MODIS, same day", "viirs_prev": "VIIRS, day before", "modis_prev": "MODIS, day before",
           "gk2a_prev": "GK2A 12:00–18:00, day before", "gk2a_after14_prev": "GK2A after 14:00, day before",
           "gk2a_after14": "GK2A after 14:00, same day (check)"}
alt.data_transformers.disable_max_rows()
st.set_page_config(page_title="FireHCHO", layout="wide")


@st.cache_data
def read(name):
    path = OUT / name
    return pd.read_feather(path) if name.endswith(".feather") else pd.read_csv(path)


def cells(d, colour, tips):
    """Map of 0.25 degree cells; no background tiles, so it needs no internet."""
    d = d.assign(x0=d.lon - 0.125, x1=d.lon + 0.125, y0=d.lat - 0.125, y1=d.lat + 0.125)
    x = alt.X("x0:Q", title="Longitude (°E)", scale=alt.Scale(domain=[68, 98], nice=False), axis=alt.Axis(grid=False))
    y = alt.Y("y0:Q", title="Latitude (°N)", scale=alt.Scale(domain=[6, 38], nice=False), axis=alt.Axis(grid=False))
    return alt.Chart(d).mark_rect(strokeWidth=0).encode(x, y, x2="x1", y2="y1", color=colour, tooltip=tips).properties(height=620)


PLACE = [alt.Tooltip("lat:Q", title="Latitude"), alt.Tooltip("lon:Q", title="Longitude")]


def india_page():
    page = OUT / "firehcho_india.html"
    if not page.exists():
        st.info("The India screen has not been built yet. Run: .venv\\Scripts\\python src\\update.py")
        return
    st.markdown("<style>.stMainBlockContainer{padding:0;max-width:none}.stMainBlockContainer iframe{height:calc(100vh - 4rem)!important;display:block}"
                ".stMain{padding-top:3.75rem;overflow:hidden}.stMainBlockContainer .stVerticalBlock{gap:0}.stAppHeader{background:#0a3580}.stAppHeader *{color:#fff!important}</style>", unsafe_allow_html=True)
    st.iframe(page, height=820, alt="Map of India: click a city for its AQI and HCHO")


def aqi_page():
    st.title("Surface AQI over India, 2025")
    severe = read("severe_day.csv").iloc[0]
    names = [f"{pd.Timestamp(2025, m, 1):%B}" for m in range(1, 13)]
    extra = f"Severe day: {pd.Timestamp(severe.date):%d %B}"
    pick = st.selectbox("Period", [*names, extra], index=10)
    d = read("aqi_severe_day.feather") if pick == extra else read("aqi_monthly.feather").query("month == @names.index(@pick) + 1")
    d = d.assign(band=pd.cut(d.aqi, [-1, 50, 100, 200, 300, 400, 500], labels=BANDS).astype(str)).drop(columns="date", errors="ignore")
    colour = alt.Color("band:N", title="AQI band", scale=alt.Scale(domain=BANDS, range=BAND_COLOURS), sort=BANDS)
    tips = [alt.Tooltip("aqi:Q", title="AQI", format=".0f"), alt.Tooltip("band:N", title="Band"),
            *[alt.Tooltip(f"{c}:Q", title=t, format=".1f") for c, t in
              [("pm25", "PM2.5 µg/m³"), ("pm10", "PM10 µg/m³"), ("no2", "NO₂ µg/m³"), ("co", "CO mg/m³"), ("o3", "O₃ µg/m³")]], *PLACE]
    dots = alt.Chart(read("stations_used.csv")).mark_circle(size=9, color="#191919", opacity=1).encode(x="lon:Q", y="lat:Q", tooltip=["station_id:N"])
    st.altair_chart(cells(d, colour, tips) + dots, width="stretch")
    st.caption("Predicted by XGBoost from satellite and weather data. Dots are CPCB stations. Accuracy is lower far from them. "
               "SO₂ could not be predicted reliably, so it is not shown alone.")
    table = d.groupby("band", observed=True).size().reindex(BANDS, fill_value=0).rename("cells").rename_axis("AQI band").reset_index()
    st.dataframe(table, hide_index=True)


def hotspot_page():
    st.title("HCHO hotspots and source regions, 2019–2025")
    a, b = st.columns(2)
    season = a.selectbox("Season", ["October-November", "March-May"])
    layer = b.selectbox("Colour shows", ["HCHO column", "VIIRS fires", "MODIS fires"])
    d = read("hcho_cells.feather").query("season == @season").assign(hcho_umol=lambda t: t.hcho * 1e6)
    col, title, ramp = {"HCHO column": ("hcho_umol", "HCHO (µmol/m²)", BLUES), "VIIRS fires": ("viirs", "Fire pixels per cell per day", ORANGES),
                        "MODIS fires": ("modis", "Fire pixels per cell per day", ORANGES)}[layer]
    colour = alt.Color(f"{col}:Q", title=title, scale=alt.Scale(range=ramp, domain=[float(d[col].quantile(0.02)), float(d[col].quantile(0.98))], clamp=True))
    tips = [alt.Tooltip("state:N", title="State"), alt.Tooltip("hcho_umol:Q", title="HCHO µmol/m²", format=".0f"),
            alt.Tooltip("viirs:Q", title="VIIRS fires", format=".3f"), alt.Tooltip("modis:Q", title="MODIS fires", format=".3f"), *PLACE]
    hot = d[d.cluster >= 0].copy()
    ring = alt.Chart(hot).mark_point(shape="square", size=22, color="#191919", strokeWidth=1.2, filled=False).encode(x="lon:Q", y="lat:Q", tooltip=tips)
    st.altair_chart(cells(d, colour, tips) + ring, width="stretch")
    st.caption("Black squares are hotspot cells: the top 5% of the season, grouped by DBSCAN.")
    st.subheader("Hotspots")
    t = read("hotspots.csv").query("season == @season").drop(columns="season")
    st.dataframe(t.assign(cluster=t.cluster + 1), hide_index=True)
    st.subheader("Link with fires, by region")
    st.dataframe(read("fire_correlation.csv").query("season == @season").drop(columns="season"), hide_index=True)
    st.caption("Spearman correlation of monthly HCHO with fires. r_temp_controlled removes the effect of temperature; low and high are its 95% interval. "
               "Correlation does not prove that fires caused a hotspot.")


def series_page():
    st.title("HCHO and fires over time, by region")
    s = read("region_series.csv")
    s["date"] = pd.to_datetime(s.date)
    region = st.selectbox("Region", sorted(s.region.unique()), index=sorted(s.region.unique()).index("Indo-Gangetic Plain"))
    d = s[s.region == region].assign(run=lambda t: t.date.dt.year.astype(str) + (t.date.dt.month > 6).astype(str))
    for col, title, colour in [("hcho_umol_m2", "HCHO column (µmol/m²)", BLUE), ("viirs", "VIIRS fire pixels per cell per day", ORANGE),
                               ("modis", "MODIS fire pixels per cell per day", ORANGE)]:
        st.markdown(f"**{title}**")
        tip = [alt.Tooltip("date:T", format="%B %Y", title="Month"), alt.Tooltip(f"{col}:Q", title=title, format=".3~f")]
        line = alt.Chart(d).mark_line(strokeWidth=2, color=colour, point=alt.OverlayMarkDef(size=60, color=colour)).encode(
            x=alt.X("date:T", title=None, axis=alt.Axis(format="%Y", tickCount="year")), y=alt.Y(f"{col}:Q", title=None), detail="run:N", tooltip=tip).properties(height=200)
        st.altair_chart(line, width="stretch")
    st.caption("Monthly means for March–May and October–November only. Lines are not joined across the months in between.")
    with st.expander("Table"):
        st.dataframe(d.drop(columns="run"), hide_index=True)


def scores_page():
    st.title("Model scores and limits")
    r = read("scores.csv")
    target = st.selectbox("Target", list(r.target.unique()), format_func=lambda t: t.upper())
    st.dataframe(r[r.target == target].drop(columns="target"), hide_index=True)
    st.caption("Scores come only from whole 2° regions the model never saw. MAE, RMSE and bias are in AQI points, µg/m³, or mg/m³ for CO.")
    if target == "so2":
        st.warning("SO₂ predictions are unreliable. Do not use them alone.")
    if "GRU + attention" not in set(r.model):
        st.info("The GRU has not been scored yet: Windows blocked PyTorch, so it has to be trained with notebooks/gru_colab.ipynb.")
    st.subheader("Late-afternoon fires in Punjab and Haryana")
    late = read("late_fire_check.csv")
    years = st.selectbox("Years", late.years.unique())
    late = late[late.years == years].assign(source=lambda t: t["fire source"].map(SOURCES))
    y = alt.Y("source:N", title=None, sort=list(SOURCES.values()), axis=alt.Axis(labelLimit=300))
    tip = [alt.Tooltip("source:N", title="Fires"), alt.Tooltip("rank r:Q", title="Rank correlation"), "low:Q", "high:Q"]
    base = alt.Chart(late)
    st.altair_chart(base.mark_rule(color=BLUE, strokeWidth=2).encode(y=y, x=alt.X("low:Q", title="Rank correlation with HCHO anomaly, 95% interval"), x2="high:Q", tooltip=tip)
                    + base.mark_circle(color=BLUE, size=90, opacity=1).encode(y=y, x="rank r:Q", tooltip=tip), width="stretch")
    st.dataframe(late.drop(columns=["years", "fire source"]), hide_index=True)
    st.subheader("Limits")
    st.markdown("""
- Accuracy is lower far from monitors.
- CPCB values here are daily averages, so the 8-hour rule for CO and O₃ could not be applied.
- Sentinel-5P passes once a day at about 13:30 and measures the whole air column, not only ground level.
- MODIS AOD was used in place of the INSAT-3D AOD that the brief lists, because no INSAT-3D files were supplied.
- GK2A fires cover only Punjab and Haryana, October–November.
- Correlation with fires does not prove that fires caused a hotspot.
""")


st.navigation([st.Page(india_page, title="India screen", default=True), st.Page(aqi_page, title="India AQI maps"), st.Page(hotspot_page, title="HCHO hotspots"),
               st.Page(series_page, title="Time series"), st.Page(scores_page, title="Scores and limits")], position="top").run()
