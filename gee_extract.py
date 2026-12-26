"""Daily satellite and weather values at your CPCB stations, from Google Earth Engine.

NOT RUN YET: it needs your own Earth Engine account.
  1. Register a Cloud project for non-commercial use at earthengine.google.com
  2. earthengine authenticate
  3. python gee_extract.py YOUR_PROJECT stations.csv 2024-10-01 2024-12-01
stations.csv needs columns: station_id, lat, lon
Exports one CSV per source to the Google Drive folder "aqi_hcho". Start with
10 stations and one month, and check your Earth Engine quota before scaling up.
"""
import sys

import ee
import pandas as pd

S5P = "COPERNICUS/S5P/OFFL/L3_"
SOURCES = {  # name: (collection, band, scale in metres, cloud limit band)
    "no2": (S5P + "NO2", "tropospheric_NO2_column_number_density", 5500, "cloud_fraction"),
    "hcho": (S5P + "HCHO", "tropospheric_HCHO_column_number_density", 5500, "cloud_fraction"),
    "so2": (S5P + "SO2", "SO2_column_number_density", 5500, "cloud_fraction"),
    "o3": (S5P + "O3", "O3_column_number_density", 5500, "cloud_fraction"),
    "co": (S5P + "CO", "CO_column_number_density", 5500, None),
    "aod": ("MODIS/061/MCD19A2_GRANULES", "Optical_Depth_055", 1000, None),
}
ERA5 = ["temperature_2m", "dewpoint_temperature_2m", "u_component_of_wind_10m",
        "v_component_of_wind_10m", "surface_pressure", "total_precipitation_sum"]


def daily(collection, bands, day, points, cloud=None):
    c = ee.ImageCollection(collection).filterDate(day, day.advance(1, "day")).filterBounds(points)
    if cloud:
        c = c.map(lambda i: i.updateMask(i.select(cloud).lt(0.3)))
    # An all-masked image keeps the band names on days with no overpass.
    empty = ee.Image.constant([0] * len(bands)).rename(bands).toFloat().updateMask(0)
    return c.select(bands).map(lambda i: i.toFloat()).merge(ee.ImageCollection([empty])).mean()


def export(name, collection, bands, scale, points, start, end, cloud=None):
    n = ee.Date(end).difference(ee.Date(start), "day").round()

    def one(k):
        day = ee.Date(start).advance(k, "day")
        fc = daily(collection, bands, day, points, cloud).reduceRegions(points, ee.Reducer.first().forEach(bands), scale)
        return fc.map(lambda f: f.set("date", day.format("YYYY-MM-dd")).setGeometry(None))

    table = ee.FeatureCollection(ee.List.sequence(0, n.subtract(1)).map(one)).flatten()
    ee.batch.Export.table.toDrive(table, description=f"{name}_{start}_{end}", folder="aqi_hcho",
                                  selectors=["station_id", "date", *bands]).start()
    print("started", name)


if __name__ == "__main__":
    project, csv, start, end = sys.argv[1:5]
    ee.Initialize(project=project)
    st = pd.read_csv(csv)
    points = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([r.lon, r.lat]), {"station_id": str(r.station_id)})
                                   for r in st.itertuples()])
    for name, (col, band, scale, cloud) in SOURCES.items():
        export(name, col, [band], scale, points, start, end, cloud)
    export("era5", "ECMWF/ERA5_LAND/DAILY_AGGR", ERA5, 11132, points, start, end)
