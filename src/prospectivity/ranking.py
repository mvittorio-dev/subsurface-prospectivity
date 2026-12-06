"""Turn a probability map into an exploration ranking: area-capture tables and lease blocks.

A probability map is only useful once it answers "where do we spend the next dollar?".
These helpers express the map the way a budget is spent: ranked area, ranked blocks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def capture_table(score, deposits, fractions=(0.01, 0.02, 0.05, 0.1, 0.2, 0.3), cell_area_km2=1.0):
    """Share of known deposits inside the top x% of ranked area, and the lift over random.

    lift = captured share / area share. A lift of 5 at 5% of the area means the model
    concentrates known deposits five times better than picking ground at random.
    """
    s = np.asarray(score, float).ravel(); d = np.asarray(deposits, bool).ravel()
    ok = np.isfinite(s); s, d = s[ok], d[ok]
    order = np.argsort(-s, kind="stable")
    cum = np.cumsum(d[order])
    rows = []
    for f in fractions:
        k = max(1, int(round(f * len(s))))
        cap = cum[k - 1] / max(d.sum(), 1)
        rows.append({"area_fraction": f, "area_km2": k * cell_area_km2, "score_cutoff": s[order][k - 1],
                     "deposits_captured": int(cum[k - 1]), "share_captured": cap, "lift": cap / f})
    return pd.DataFrame(rows)


def aggregate_blocks(prob, block, deposits=None, sd=None, transform=None, extra: dict | None = None):
    """Summarise a cell grid into square blocks of ``block`` x ``block`` cells.

    Returns one row per block with mean and max probability, the expected number of
    deposit-bearing cells (sum of probabilities), optional mean uncertainty and count of
    known deposit cells, a rank (1 = best by mean probability) and, if ``transform`` is
    given, the block bounds in map units. Blocks that are mostly outside the data
    (more than half NaN) are dropped.
    """
    p = np.asarray(prob, float)
    nr, nc = p.shape
    rows = []
    for i in range(0, nr, block):
        for j in range(0, nc, block):
            w = p[i:i + block, j:j + block]
            if np.isnan(w).mean() > 0.5:
                continue
            r = {"block_row": i // block, "block_col": j // block, "cells": int(np.isfinite(w).sum()),
                 "mean_prob": float(np.nanmean(w)), "max_prob": float(np.nanmax(w)),
                 "expected_cells": float(np.nansum(w))}
            if sd is not None:
                r["mean_sd"] = float(np.nanmean(np.asarray(sd, float)[i:i + block, j:j + block]))
            if deposits is not None:
                r["known_deposit_cells"] = int(np.asarray(deposits, bool)[i:i + block, j:j + block].sum())
            for k, v in (extra or {}).items():
                r[k] = float(np.nanmean(np.asarray(v, float)[i:i + block, j:j + block]))
            if transform is not None:
                a = transform
                r.update(xmin=a.c + j * a.a, xmax=a.c + min(j + block, nc) * a.a,
                         ymax=a.f + i * a.e, ymin=a.f + min(i + block, nr) * a.e)
            rows.append(r)
    df = pd.DataFrame(rows).sort_values("mean_prob", ascending=False, kind="stable")
    df["rank"] = np.arange(1, len(df) + 1)
    return df.reset_index(drop=True)


def blocks_geodataframe(df, crs):
    """Polygons for the output of :func:`aggregate_blocks` (needs geopandas/shapely)."""
    import geopandas as gpd
    from shapely.geometry import box
    geoms = [box(r.xmin, r.ymin, r.xmax, r.ymax) for r in df.itertuples()]
    return gpd.GeoDataFrame(df.copy(), geometry=geoms, crs=crs)
