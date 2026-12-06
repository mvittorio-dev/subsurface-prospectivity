"""Write the prospectivity results as GIS files and draw a map.

    python examples/gis_outputs.py            # files in docs/sample_outputs, map in docs/figures
    python examples/gis_outputs.py --quick    # small run into a temp folder

Outputs (synthetic basin, placed in UTM zone 31N so the files carry a real CRS):
  prospectivity.tif   bands: gbm_probability_spatial_cv, wofe_posterior, true_probability (1 km cells)
  covariates.tif      one band per evidence layer
  discoveries.gpkg    discovery points; layer cv_blocks = the spatial-CV blocks
"""
import argparse
import pathlib
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="small run into a temp folder (CI)")
args = ap.parse_args()
ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = pathlib.Path(tempfile.mkdtemp()) if args.quick else ROOT / "docs" / "sample_outputs"
FIG = OUT if args.quick else ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
TAGS = {"synthetic": "true", "source": ROOT.name, "note": "synthetic demo data with a made-up location"}

import geopandas as gpd
import pandas as pd
from shapely.geometry import box
from sklearn.ensemble import HistGradientBoostingClassifier

from prospectivity import make_basin, weights_of_evidence, wofe_posterior
from prospectivity.spatial_cv import SpatialBlockKFold
from prospectivity.geoout import grid_transform, map_panel, points, write_geotiff, write_vector

CRS, X0, Y0, CELL = "EPSG:32631", 500_000.0, 6_600_000.0, 1000.0   # 1 km cells
n = 60 if args.quick else 160
B = make_basin(n, seed=2)
cov, D = B["covariates"], B["deposits"]
evidence = {"deep_basin": cov["basin_depth"] > 0.5, "gravity_low": cov["gravity"] < -0.5,
            "near_fault": cov["dist_fault_km"] < 3, "hot": cov["heat_flow"] > 0.5}
post = wofe_posterior(evidence, weights_of_evidence(evidence, D), D)
X = np.column_stack([cov[k].ravel() for k in cov])
# Out-of-fold probabilities: each cell is predicted by a model that never saw its 20 km block,
# which is what the map would look like in unexplored acreage.
prob = np.zeros(D.size)
for tr, te in SpatialBlockKFold(B["coords"], block_size=20, n_splits=5, buffer=3).split(X):
    gb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0)
    prob[te] = gb.fit(X[tr], D.ravel()[tr]).predict_proba(X[te])[:, 1]
prob = prob.reshape(D.shape)

T = grid_transform(X0, Y0, CELL)
write_geotiff(OUT / "prospectivity.tif", np.stack([prob, post, B["p_true"]]), T, CRS,
              band_names=["gbm_probability_spatial_cv", "wofe_posterior", "true_probability"], tags=TAGS)
write_geotiff(OUT / "covariates.tif", np.stack([cov[k] for k in cov]), T, CRS, band_names=list(cov), tags=TAGS)

r, c = np.nonzero(D)
disc = pd.DataFrame({"row": r, "col": c, "x": X0 + (c + 0.5) * CELL, "y": Y0 - (r + 0.5) * CELL})
disc_gdf = points(disc, "x", "y", CRS)
write_vector(disc_gdf, OUT / "discoveries.gpkg", "discoveries")
bs = 20
blocks = gpd.GeoDataFrame(
    [{"block": f"{i}-{j}", "geometry": box(X0 + j * bs * CELL, Y0 - (i + 1) * bs * CELL,
                                           X0 + (j + 1) * bs * CELL, Y0 - i * bs * CELL)}
     for i in range(int(np.ceil(n / bs))) for j in range(int(np.ceil(n / bs)))], crs=CRS)
write_vector(blocks, OUT / "discoveries.gpkg", "cv_blocks")

fig, ax = plt.subplots(1, 2, figsize=(13, 5.6))
map_panel(ax[0], prob, T, "Gradient boosting, out-of-block predictions", "magma", "probability")
ax[0].scatter(disc.x / 1000, disc.y / 1000, s=4, c="cyan", label="discoveries")
top = prob >= np.quantile(prob, 0.9)
ax[0].contour(np.flipud(top.astype(float)), levels=[0.5], colors="white", linewidths=0.8,
              extent=(X0 / 1000, (X0 + n * CELL) / 1000, (Y0 - n * CELL) / 1000, Y0 / 1000))
ax[0].legend(loc="lower left", fontsize=8)
map_panel(ax[1], post, T, "Weights-of-evidence posterior", "magma", "probability")
blocks.boundary.affine_transform([1e-3, 0, 0, 1e-3, 0, 0]).plot(ax=ax[1], color="white", lw=0.5)
ax[1].set_xlim(X0 / 1000, (X0 + n * CELL) / 1000); ax[1].set_ylim((Y0 - n * CELL) / 1000, Y0 / 1000)
fig.suptitle("Synthetic basin (UTM 31N). White outline: top 10% of area. Right: 20 km spatial-CV blocks", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "prospectivity_map.png", dpi=120)
print("wrote", sorted(p.name for p in OUT.iterdir()))
