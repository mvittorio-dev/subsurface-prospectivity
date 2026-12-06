"""Loader for the real-data sample shipped in data/nevada_gold (see its README).

North-central Nevada, 2 km cells in UTM zone 11N (EPSG:32611). Evidence layers are built
from USGS SGMC geology and faults, NOAA GRAV2022 (beta) Bouguer gravity and NOAA EMAG2v3
magnetics; training sites are USGS MRDS records that list gold. All sources are US public
domain or CC0; the EMAG2v3 copy used was the CC BY 4.0 NumPy repackaging on Zenodo.
Needs ``pip install ".[gis]"``.
"""
from __future__ import annotations

import pathlib

import numpy as np

DEFAULT = pathlib.Path(__file__).resolve().parents[2] / "data" / "nevada_gold"


def data_dir(path=None) -> pathlib.Path:
    p = pathlib.Path(path) if path else DEFAULT
    if not (p / "evidence.tif").exists():
        raise FileNotFoundError(f"Nevada sample not found in {p}. Clone the repository (the data are "
                                "not in the wheel) or pass path=.")
    return p


def points_to_grid(x, y, transform, shape):
    """Count points per cell. Points outside the grid are ignored."""
    a = transform
    col = np.floor((np.asarray(x) - a.c) / a.a).astype(int)
    row = np.floor((np.asarray(y) - a.f) / a.e).astype(int)
    ok = (row >= 0) & (row < shape[0]) & (col >= 0) & (col < shape[1])
    grid = np.zeros(shape, int)
    np.add.at(grid, (row[ok], col[ok]), 1)
    return grid


def load_nevada_gold(path=None, producers_only=True, gold_primary=True, exclude_placer=True):
    """Return a dict with evidence arrays, grid info, site table and label grid.

    Training sites (defaults): MRDS records with development status "Producer" or "Past
    Producer", gold listed first among the commodities, and no "placer" in the site name
    (placers are reworked gold in young gravels, a different deposit model from the
    bedrock lode and disseminated deposits the evidence layers describe). ``all_sites``
    keeps every MRDS gold record in the grid, which the tutorial uses as a rough map of
    where people have looked.

    keys: ``evidence`` {band name: 2-D float array}, ``transform``, ``crs``, ``shape``,
    ``sites`` (GeoDataFrame in the grid CRS, only sites inside the grid), ``deposits``
    (bool grid: cell holds at least one training site), ``coords`` (cell-centre x, y in m).
    """
    import geopandas as gpd
    import rasterio
    p = data_dir(path)
    with rasterio.open(p / "evidence.tif") as src:
        arr = src.read().astype(float)
        names = list(src.descriptions)
        T, crs = src.transform, src.crs
    shape = arr.shape[1:]
    all_sites = gpd.read_file(p / "mrds_gold.gpkg").to_crs(crs)
    all_sites["gold_primary"] = all_sites["CODE_LIST"].str.split().str[0].eq("AU")
    all_sites["placer_by_name"] = all_sites["SITE_NAME"].str.contains("placer", case=False, na=False)
    keep = np.ones(len(all_sites), bool)
    if producers_only:
        keep &= all_sites["producer"].astype(bool).to_numpy()
    if gold_primary:
        keep &= all_sites["gold_primary"].to_numpy()
    if exclude_placer:
        keep &= ~all_sites["placer_by_name"].to_numpy()
    sites = all_sites[keep]
    counts = points_to_grid(sites.geometry.x, sites.geometry.y, T, shape)
    a = T
    def inside(g):
        return ((g.geometry.x >= a.c) & (g.geometry.x < a.c + shape[1] * a.a)
                & (g.geometry.y <= a.f) & (g.geometry.y > a.f + shape[0] * a.e))
    rows, cols = np.mgrid[:shape[0], :shape[1]]
    coords = np.column_stack([(a.c + (cols.ravel() + 0.5) * a.a), (a.f + (rows.ravel() + 0.5) * a.e)])
    return {"evidence": dict(zip(names, arr)), "transform": T, "crs": crs, "shape": shape,
            "sites": sites[inside(sites)].copy(), "all_sites": all_sites[inside(all_sites)].copy(), "site_counts": counts, "deposits": counts > 0, "coords": coords,
            "path": p}
