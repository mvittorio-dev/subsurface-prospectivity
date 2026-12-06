"""Rebuild the real-data sample in data/nevada_gold/ from its public sources.

    pip install -e ".[gis,fetch]"
    python scripts/build_nevada_gold.py --emag /path/to/EMAG2_V3_20170530.npz

You do not need to run this to use the tutorial: its outputs are committed. It is here so
that every number in the tutorial can be traced back to the public source. Sources (all
US-government public domain or CC0; see data/nevada_gold/README.md):

  MRDS (USGS)          mineral sites, from the USGS-hosted ArcGIS feature service
  SGMC (USGS)          geologic units and mapped faults, ArcGIS feature services
  GRAV2022 beta (NOAA) refined Bouguer anomaly, LERC-encoded tiled image service
  EMAG2v3 (NOAA)       magnetic anomaly at 4 km altitude; Zenodo NumPy copy (CC BY 4.0,
                       record 3245551, ~500 MB) of the NOAA grid, passed with --emag
  Natural Earth        state lines, roads, towns, lakes (public domain)
"""
from __future__ import annotations

import argparse
import json
import pathlib
import urllib.parse
import urllib.request

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "nevada_gold"
BBOX = (-117.8, 39.5, -115.3, 41.8)          # lon/lat: north-central Nevada
CRS = "EPSG:32611"                          # UTM zone 11N, metres
CELL = 2000.0                               # 2 km cells

MRDS = ("https://services.arcgis.com/v01gqwM5QqNysAAi/arcgis/rest/services/"
        "Mineral_Resources_Data_System_MRDS_Compact_Version/FeatureServer/0")
SGMC_POLY = ("https://services2.arcgis.com/FiaPA4ga0iQKduv3/arcgis/rest/services/"
             "State_Geologic_Map_Compilation_%E2%80%93_Geology/FeatureServer/0")
SGMC_LINE = ("https://services2.arcgis.com/FiaPA4ga0iQKduv3/arcgis/rest/services/"
             "Geology_Lines/FeatureServer/0")
GRAV = ("https://tiledimageservices2.arcgis.com/C8EMgrsFcRFL6LrL/arcgis/rest/services/"
        "GRAV2022_beta_v0/ImageServer")
NE = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"


def get(url, params=None):
    if params:
        url += "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def query_features(layer, where="1=1", fields="*", out_sr=4326, offset_simplify=None):
    """Page through an ArcGIS feature layer inside BBOX and return a GeoDataFrame."""
    import geopandas as gpd
    feats, start = [], 0
    while True:
        p = {"where": where, "geometry": ",".join(map(str, BBOX)), "geometryType": "esriGeometryEnvelope",
             "inSR": 4326, "spatialRel": "esriSpatialRelIntersects", "outFields": fields,
             "outSR": out_sr, "f": "geojson", "resultOffset": start, "resultRecordCount": 2000}
        if offset_simplify:
            p["maxAllowableOffset"] = offset_simplify
        d = json.loads(get(layer + "/query", p))
        feats += d["features"]
        if len(d["features"]) < 2000:
            break
        start += 2000
    gdf = gpd.GeoDataFrame.from_features(feats, crs=f"EPSG:{out_sr}")
    return gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]


def grid():
    """Largest north-up UTM rectangle inside the lon/lat box, snapped to whole cells."""
    from pyproj import Transformer

    from prospectivity.geoout import grid_transform
    t = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
    W, S, E, N = BBOX
    k = np.linspace(0, 1, 60)
    west = t.transform(np.full(60, W), S + k * (N - S)); east = t.transform(np.full(60, E), S + k * (N - S))
    south = t.transform(W + k * (E - W), np.full(60, S)); north = t.transform(W + k * (E - W), np.full(60, N))
    x0 = np.ceil(max(west[0]) / CELL) * CELL; x1 = np.floor(min(east[0]) / CELL) * CELL
    y0 = np.ceil(max(south[1]) / CELL) * CELL; y1 = np.floor(min(north[1]) / CELL) * CELL
    return grid_transform(x0, y1, CELL), (int((y1 - y0) / CELL), int((x1 - x0) / CELL))


def lerc_mosaic(url, level):
    """Fetch the LERC tiles covering BBOX from a tiled ArcGIS image service."""
    import lerc
    info = json.loads(get(url, {"f": "json"}))
    ti = info["tileInfo"]
    ox, oy = ti["origin"]["x"], ti["origin"]["y"]
    res = [lod["resolution"] for lod in ti["lods"] if lod["level"] == level][0]
    W, S, E, N = BBOX
    if ox > 0:                                   # service uses 0..360 longitudes
        W, E = W + 360, E + 360
    span = 256 * res
    c0, c1 = int((W - ox) // span), int((E - ox) // span)
    r0, r1 = int((oy - N) // span), int((oy - S) // span)
    mos = np.full(((r1 - r0 + 1) * 256, (c1 - c0 + 1) * 256), np.nan, "float32")
    for r in range(r0, r1 + 1):
        for c in range(c0, c1 + 1):
            out = lerc.decode(get(f"{url}/tile/{level}/{r}/{c}"))
            a, mask = np.asarray(out[1], "float32"), out[2]
            if mask is not None:
                a = np.where(np.asarray(mask) > 0, a, np.nan)
            mos[(r - r0) * 256:(r - r0 + 1) * 256, (c - c0) * 256:(c - c0 + 1) * 256] = a[:256, :256]
    from rasterio.transform import from_origin
    x0 = ox + c0 * span - (360 if ox > 0 else 0)
    return mos, from_origin(x0, oy - r0 * span, res, res)


def warp(src, src_transform, dst_transform, shape, src_crs="EPSG:4326"):
    from rasterio.warp import Resampling, reproject
    dst = np.full(shape, np.nan, "float32")
    reproject(src, dst, src_transform=src_transform, src_crs=src_crs, dst_transform=dst_transform,
              dst_crs=CRS, resampling=Resampling.bilinear, src_nodata=np.nan, dst_nodata=np.nan)
    return dst


def emag_grid(npz):
    d = np.load(npz)["data"]
    W, S, E, N = BBOX
    m = (d[:, 0] > W - 0.2) & (d[:, 0] < E + 0.2) & (d[:, 1] > S - 0.2) & (d[:, 1] < N + 0.2)
    d = d[m]
    lons, lats = np.unique(d[:, 0]), np.unique(d[:, 1])[::-1]
    arr = np.full((len(lats), len(lons)), np.nan, "float32")
    ci = np.searchsorted(lons, d[:, 0]); ri = len(lats) - 1 - np.searchsorted(lats[::-1], d[:, 1])
    up = d[:, 3].astype("float32"); up[up > 9e4] = np.nan
    arr[ri, ci] = up
    from rasterio.transform import from_origin
    res = float(np.median(np.diff(lons)))
    return arr, from_origin(lons[0] - res / 2, lats[0] + res / 2, res, res)


def lith_groups(g):
    """Simplified lithology groups from SGMC attributes (see data README)."""
    major = (g["MAJOR1"].fillna("") + " " + g["MAJOR2"].fillna("") + " " + g["MAJOR3"].fillna("")).str.lower()
    name = g["UNIT_NAME"].fillna("").str.lower()
    age = g["AGE_MAX"].fillna("")
    txt = major + " " + name
    paleozoic = age.str.contains("Paleozoic")
    carbonate = paleozoic & txt.str.contains(r"limestone|dolostone|dolomite|marble|carbonate")
    intrusive = txt.str.contains(r"granit|granodiorit|diorit|monzonit|gabbro|hypabyssal|intrusive|pluton|stock")
    young = age.str.contains(r"Quaternary|Neogene")
    clastic = g["MAJOR1"].fillna("").str.contains(
        r"Coarse-detrital|Gravel|Sedimentary$|Conglomerate|Sandstone|Clastic|Siltstone|Alluvium", regex=True)
    cover = young & clastic
    grp = np.select([cover, intrusive, carbonate, txt.str.contains(r"volcanic|andesite|rhyolite|basalt|dacite|tuff")],
                    ["young basin fill", "intrusive", "Paleozoic carbonate", "volcanic"], "other sedimentary/metamorphic")
    return grp


def lithodiversity(geo, T, shape, fine=250.0, window_km=5.0):
    """Number of distinct SGMC map units in a 5 x 5 km window around each cell centre
    (the measure of Mihalasky & Bonham-Carter, 2001)."""
    from rasterio import features

    from prospectivity.geoout import grid_transform
    codes, uniq = np.unique(geo["SGMC_LABEL"].fillna("?"), return_inverse=True)
    f = int(CELL / fine)
    Tf = grid_transform(T.c, T.f, fine)
    ids = features.rasterize(((g, i + 1) for g, i in zip(geo.geometry, uniq)), out_shape=(shape[0] * f, shape[1] * f),
                             transform=Tf, fill=0, dtype="int32")
    h = int(window_km * 1000 / fine) // 2
    out = np.zeros(shape, "float32")
    for r in range(shape[0]):
        for c in range(shape[1]):
            rc, cc = r * f + f // 2, c * f + f // 2
            w = ids[max(rc - h, 0):rc + h, max(cc - h, 0):cc + h]
            out[r, c] = len(np.unique(w[w > 0]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emag", required=True, help="EMAG2_V3_20170530.npz from Zenodo record 3245551")
    a = ap.parse_args()
    import geopandas as gpd
    from rasterio import features
    from scipy import ndimage

    from prospectivity.geoout import write_geotiff, write_vector
    OUT.mkdir(parents=True, exist_ok=True)
    T, shape = grid()
    print("grid", shape, T)

    # 1. MRDS sites with gold among the listed commodities
    mrds = query_features(MRDS, where="CODE_LIST LIKE '% AU%'",
                          fields="DEP_ID,SITE_NAME,DEV_STAT,CODE_LIST,URL")
    mrds["producer"] = mrds["DEV_STAT"].isin(["Producer", "Past Producer"])
    mrds["lon"], mrds["lat"] = mrds.geometry.x.round(5), mrds.geometry.y.round(5)
    write_vector(mrds, OUT / "mrds_gold.gpkg", "mrds_gold_sites")
    print("MRDS gold sites", len(mrds), "producers", int(mrds.producer.sum()))

    # 2. SGMC geology (simplified ~100 m) and faults, in UTM 11N
    geo = query_features(SGMC_POLY, fields="SGMC_LABEL,UNIT_NAME,AGE_MIN,AGE_MAX,MAJOR1,MAJOR2,MAJOR3",
                         out_sr=32611, offset_simplify=100)
    geo["lith_group"] = lith_groups(geo)
    geo = geo[["SGMC_LABEL", "UNIT_NAME", "AGE_MAX", "MAJOR1", "lith_group", "geometry"]]
    faults = query_features(SGMC_LINE, where="DESCRIPTION LIKE '%ault%'", fields="DESCRIPTION",
                            out_sr=32611, offset_simplify=100)
    # GeoParquet keeps these under the size budget (a GeoPackage of the same layers is ~8 MB)
    geo.to_parquet(OUT / "sgmc_units.parquet", compression="zstd")
    faults.to_parquet(OUT / "sgmc_faults.parquet", compression="zstd")
    print("units", len(geo), "faults", len(faults))

    def burn(mask_gdf):
        return features.rasterize(((g, 1) for g in mask_gdf.geometry), out_shape=shape, transform=T,
                                  fill=0, dtype="uint8", all_touched=False)
    carb = burn(geo[geo.lith_group == "Paleozoic carbonate"])
    intr = burn(geo[geo.lith_group == "intrusive"])
    cover = burn(geo[geo.lith_group == "young basin fill"])
    fault_r = features.rasterize(((g, 1) for g in faults.geometry), out_shape=shape, transform=T,
                                 fill=0, dtype="uint8", all_touched=True)
    km = CELL / 1000
    lithodiv = lithodiversity(geo, T, shape)
    d_fault = ndimage.distance_transform_edt(fault_r == 0) * km
    d_intr = ndimage.distance_transform_edt(intr == 0) * km
    d_carb = ndimage.distance_transform_edt(carb == 0) * km

    # 3. Gravity: GRAV2022 beta refined Bouguer anomaly (mGal), 1 arc-minute tiles
    gm, gt = lerc_mosaic(GRAV, 5)
    bouguer = warp(gm, gt, T, shape)
    # horizontal gradient magnitude (mGal/km) of a lightly smoothed grid (sigma = 1 cell),
    # so that resampling noise does not dominate the derivative
    gy, gx = np.gradient(ndimage.gaussian_filter(bouguer, 1.0), km)
    hgm = np.hypot(gx, gy)

    # 4. Magnetics: EMAG2v3 upward-continued to 4 km (nT)
    em, et = emag_grid(a.emag)
    mag = warp(em, et, T, shape)

    bands = {"bouguer_mgal": bouguer, "bouguer_hgm_mgal_per_km": hgm, "mag_anomaly_nT": mag,
             "dist_fault_km": d_fault, "dist_carbonate_km": d_carb, "dist_intrusive_km": d_intr,
             "young_basin_fill": cover.astype("float32"),
             "lithodiversity_5km": lithodiv}
    write_geotiff(OUT / "evidence.tif", np.stack([bands[k].astype("float32") for k in bands]), T, CRS,
                  band_names=list(bands), nodata=np.nan,
                  tags={"source": "see data/nevada_gold/README.md", "cell_size_m": CELL})
    print({k: (float(np.nanmin(v)), float(np.nanmax(v))) for k, v in bands.items()})

    # 5. Natural Earth reference layers, clipped
    from shapely.geometry import box
    clip = box(BBOX[0] - 0.5, BBOX[1] - 0.5, BBOX[2] + 0.5, BBOX[3] + 0.5)
    for name, layer in [("ne_10m_admin_1_states_provinces_lines", "state_lines"), ("ne_10m_roads", "roads"),
                        ("ne_10m_populated_places_simple", "towns"), ("ne_10m_lakes", "lakes")]:
        g = gpd.read_file(NE + name + ".geojson")
        g = g[g.intersects(clip)].clip(clip)
        keep = [c for c in ["name", "type", "pop_max", "featurecla"] if c in g.columns]
        write_vector(g[keep + ["geometry"]], OUT / "basemap.gpkg", layer)
        print(layer, len(g))
    # small-scale states for the locator inset
    st = gpd.read_file(NE.replace("ne_10m", "ne_50m") + "ne_50m_admin_1_states_provinces.geojson")
    st = st[st["iso_a2"].eq("US") & st.intersects(box(-125, 31, -102, 49.5))]
    write_vector(st[["name", "geometry"]], OUT / "basemap.gpkg", "states_west")


if __name__ == "__main__":
    main()
