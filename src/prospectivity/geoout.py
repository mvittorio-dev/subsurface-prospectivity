"""Write results as standard GIS files and draw quick maps.

Rasters go to Cloud-Optimized-style GeoTIFF (tiled, compressed, overviews) through
rasterio; vectors go to GeoPackage, GeoParquet, FlatGeobuf or GeoJSON through geopandas.
These open directly in ArcGIS Pro, QGIS and GeoLibre, and in Python with rasterio,
rioxarray, geopandas or xarray. Install with ``pip install ".[gis]"``.
"""
from __future__ import annotations

import pathlib

import numpy as np

VECTOR_DRIVERS = {".gpkg": "GPKG", ".fgb": "FlatGeobuf", ".geojson": "GeoJSON", ".json": "GeoJSON",
                  ".shp": "ESRI Shapefile"}


def grid_transform(x_min: float, y_max: float, res_x: float, res_y: float | None = None):
    """Affine transform for a north-up grid whose top-left corner is (x_min, y_max)."""
    from rasterio.transform import from_origin
    return from_origin(x_min, y_max, res_x, res_y or res_x)


def write_geotiff(path, data, transform, crs, nodata=None, band_names=None, tags=None,
                  overviews=True) -> pathlib.Path:
    """Write a 2-D array or a (bands, rows, cols) stack as a tiled, compressed GeoTIFF."""
    import rasterio
    from rasterio.enums import Resampling
    arr = np.asarray(data)
    if arr.ndim == 2:
        arr = arr[None]
    if arr.dtype == bool:
        arr = arr.astype("uint8")
    if arr.dtype == np.float64:
        arr = arr.astype("float32")
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows, cols = arr.shape[1:]
    block = 256 if min(rows, cols) >= 256 else 16 * max(1, min(rows, cols) // 16)
    profile = dict(driver="GTiff", height=rows, width=cols, count=arr.shape[0], dtype=arr.dtype,
                   crs=crs, transform=transform, compress="deflate", tiled=block >= 16,
                   blockxsize=max(block, 16), blockysize=max(block, 16))
    if nodata is not None:
        profile["nodata"] = nodata
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr)
        for i, name in enumerate(band_names or [], start=1):
            dst.set_band_description(i, name)
        if tags:
            dst.update_tags(**{k: str(v) for k, v in tags.items()})
        if overviews and min(rows, cols) >= 64:
            dst.build_overviews([2, 4], Resampling.average)
    return path


def write_vector(gdf, path, layer: str | None = None) -> pathlib.Path:
    """Write a GeoDataFrame; format from the suffix (.gpkg, .parquet, .fgb, .geojson, .shp)."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        gdf.to_parquet(path)
    else:
        kw = {"driver": VECTOR_DRIVERS[path.suffix]}
        if layer and path.suffix == ".gpkg":
            kw["layer"] = layer
        gdf.to_file(path, **kw)
    return path


def points(df, x="lon", y="lat", crs="EPSG:4326"):
    import geopandas as gpd
    return gpd.GeoDataFrame(df.copy(), geometry=gpd.points_from_xy(df[x], df[y]), crs=crs)


def cells(df, transform, crs, row="row", col="col"):
    """Grid cells (row, col) as square polygons in the raster's CRS."""
    import geopandas as gpd
    from shapely.geometry import box
    a = transform
    geoms = [box(a.c + c * a.a, a.f + (r + 1) * a.e, a.c + (c + 1) * a.a, a.f + r * a.e)
             for r, c in zip(df[row], df[col])]
    return gpd.GeoDataFrame(df.copy(), geometry=geoms, crs=crs)


def extent(transform, shape):
    """matplotlib ``extent`` (left, right, bottom, top) for an array drawn with imshow."""
    rows, cols = shape[-2:]
    a = transform
    return (a.c, a.c + cols * a.a, a.f + rows * a.e, a.f)


def map_panel(ax, data, transform, title="", cmap="viridis", label="", vmin=None, vmax=None,
              km=True):
    """imshow a georeferenced array with map coordinates (km if the CRS is metric)."""
    ext = extent(transform, np.shape(data))
    if km:
        ext = tuple(v / 1000 for v in ext)
    im = ax.imshow(data, extent=ext, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("easting (km)" if km else "x"); ax.set_ylabel("northing (km)" if km else "y")
    if label:
        import matplotlib.pyplot as plt
        plt.colorbar(im, ax=ax, shrink=0.75, label=label)
    return im


def polygons_from_labels(labels, transform, crs, names: dict | None = None, min_pixels: int = 1,
                         background: int = 0):
    """Vectorise a class raster into polygons (one per connected patch) with area in m²."""
    import geopandas as gpd
    from rasterio import features
    from shapely.geometry import shape
    arr = np.asarray(labels).astype("int32")
    rows = []
    for geom, val in features.shapes(arr, mask=arr != background, transform=transform):
        g = shape(geom)
        if g.area >= min_pixels * abs(transform.a * transform.e):
            rows.append({"class_id": int(val), "class": (names or {}).get(int(val), str(int(val))),
                         "area_m2": g.area, "geometry": g})
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=crs) if rows else \
        gpd.GeoDataFrame({"class_id": [], "class": [], "area_m2": []}, geometry=[], crs=crs)
