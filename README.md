# subsurface-prospectivity

Machine-learning prospectivity mapping for oil and gas, geothermal, critical minerals and CO₂-storage screening, using spatial block cross-validation so that the accuracy you report holds up in new acreage.

![CI](https://github.com/mvittorio-dev/subsurface-prospectivity/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

![demo](docs/figures/prospectivity.png)

## Background

Prospectivity models rank where in a basin or region a resource is most likely, so that limited seismic, drilling or field budgets go where they matter. ML models such as random forests and gradient boosting often report AUC > 0.95, and then fail in new acreage. The reason is spatial autocorrelation. With random cross-validation, a test cell's neighbours sit in the training set, so the model memorises local clusters instead of learning geology.

The demo shows how large the effect is:

```
GBM, geology only        random-CV AUC 0.975  |  spatial-CV AUC 0.881  |  optimism +0.094
RF + x/y coordinates     random-CV AUC 0.984  |  spatial-CV AUC 0.859  |  optimism +0.124
```

Adding coordinates looks better under random CV and is worse where it counts, in unexplored blocks.

## Tutorial with real data: gold in north-central Nevada

**[docs/tutorial.md](docs/tutorial.md)** walks through a full study step by step on public data
(USGS MRDS gold producers, USGS state geologic map, NOAA gravity and magnetics): preparing evidence
layers, weights of evidence, gradient boosting, random against spatial cross-validation, success-rate
curves, a ranked list of 10 x 10 km blocks, uncertainty, and label bias. It ends with short
summaries of published studies in minerals, geothermal, oil and CO₂ storage. Run it with
`python examples/tutorial_nevada_gold.py`.

![Ranked blocks, Nevada](docs/figures/tutorial_06_ranking.png)

The headline result on real data:

```
model                               random-CV AUC   spatial-block-CV AUC (20 km blocks)
weights of evidence                     0.776             0.766
gradient boosting, geology layers       0.831             0.767
gradient boosting, x/y coordinates only 0.829             0.663
```

Random CV says gradient boosting is clearly better than weights of evidence; tested on unseen
20 km blocks, the two are equal, and a model that only knows the coordinates collapses. In the top
10% of the area the honest models capture about a third of the known producer cells (lift about
3.4). Re-estimating the weights on explored ground only shrinks every contrast by 13 to 55%, a
measure of how much the map reflects where people have looked.

## Features

| Module | Contents |
|---|---|
| `wofe` | Weights of Evidence: W+, W−, contrast, studentised contrast, posterior map, `threshold_scan` / `best_threshold` for continuous layers, `ci_ratio` conditional-independence check. Still the transparent baseline regulators and geologists trust. |
| `spatial_cv` | `SpatialBlockKFold`, a scikit-learn-compatible splitter with an optional buffer zone, plus `compare_cv` to report the random-vs-spatial optimism gap |
| `curves` | Success-rate / prediction-rate curves: share of discoveries captured per share of area ranked, which matches how exploration budgets are spent |
| `ranking` | `capture_table` (share of deposits per share of ranked area, with lift) and `aggregate_blocks` (rank lease or licence blocks, with uncertainty and known-deposit counts) |
| `uncertainty` | `spatial_cv_ensemble` (out-of-block predictions over many shifted block layouts: mean, SD, AUC spread) and `top_frequency` (how often a cell ranks in the top x%) |
| `datasets` | `load_nevada_gold` for the real-data sample in [`data/nevada_gold/`](data/nevada_gold/), `points_to_grid` |
| `synthetic` | A basin with gravity, magnetics, depth-to-basement, heat flow, faults and clustered discoveries, plus spatially smooth *noise* layers that fool random CV |

## Quick start

```bash
pip install -e ".[dev]"
python examples/demo.py
python examples/tutorial_nevada_gold.py   # real-data tutorial, see docs/tutorial.md
```

```python
from prospectivity import SpatialBlockKFold
from sklearn.model_selection import cross_val_score
cv = SpatialBlockKFold(coords, block_size=20_000, n_splits=5, buffer=5_000)   # metres
cross_val_score(model, X, y, cv=cv, scoring="roc_auc")
```

## Applications beyond oil and gas

The same workflow applies to any presence-only or sparse-label spatial target:

- **Geothermal** favourability (heat flow, faults, permeability proxies)
- **Critical minerals** (lithium brines, REE, copper porphyry) for supply-chain security
- **CO₂ storage** and hydrogen subsurface screening
- **Species distribution** and landslide susceptibility (the spatial-CV problem is identical)

## Free data to try

USGS National Geophysical Database (gravity and magnetics), USGS MRDS / USMIN mineral occurrences, state geological survey well databases, NREL geothermal heat-flow maps, BGS / EGDI (Europe)

## Data

- [`data/nevada_gold/`](data/nevada_gold/): about 2.5 MB of real public data (US public domain, CC0 and CC BY 4.0 sources), with sources, licences, processing and limits in its README. Rebuild it with `scripts/build_nevada_gold.py`.
- `prospectivity.synthetic.make_basin`: a synthetic basin for the quick demo and the tests. Its numbers are clearly labelled as synthetic.

## Maps and GIS files

`python examples/gis_outputs.py` writes the results as standard GIS files and draws the map below. Copies are in [`docs/sample_outputs/`](docs/sample_outputs/) (synthetic basin, placed in UTM zone 31N so the files carry a real CRS).

![map](docs/figures/prospectivity_map.png)

| File | Contents |
|---|---|
| [`prospectivity.tif`](docs/sample_outputs/prospectivity.tif) | bands: gbm_probability_spatial_cv, wofe_posterior, true_probability (1 km cells) |
| [`covariates.tif`](docs/sample_outputs/covariates.tif) | one band per evidence layer |
| [`discoveries.gpkg`](docs/sample_outputs/discoveries.gpkg) | discovery points; layer cv_blocks = the spatial-CV blocks |
| [`nevada_gold/prospectivity.tif`](docs/sample_outputs/nevada_gold/) | real data: out-of-block gradient-boosting probability (mean, SD, top-10% frequency) and weights-of-evidence posterior, UTM 11N, 2 km |
| [`nevada_gold/targets.gpkg`](docs/sample_outputs/nevada_gold/) | real data: ranked 10 x 10 km blocks, top-5% target polygons, training sites |

GeoTIFFs are tiled and compressed with overviews, and every band is named. GeoPackages can hold several layers. Both open directly in ArcGIS Pro (drag into the map or Add Data), QGIS (Layer > Add Layer, or drag and drop) and GeoLibre, and in Python:

```python
import rasterio
with rasterio.open("docs/sample_outputs/prospectivity.tif") as src:
    print(src.crs, src.descriptions)
    band1 = src.read(1)
import geopandas as gpd
print(gpd.list_layers("docs/sample_outputs/discoveries.gpkg"))
gdf = gpd.read_file("docs/sample_outputs/discoveries.gpkg")
```

The writers are in `prospectivity.geoout` (`write_geotiff`, `write_vector`, `polygons_from_labels`) if you want the same outputs from your own data. They need `pip install ".[gis]"` (rasterio, geopandas, pyarrow).

## Learning with this repo

If you are studying spatial machine learning, this repo doubles as a course module: weights of evidence, why random cross-validation flatters maps (and how block size changes the answer), and ranking ground for an exploration budget. The questions and exercises are in [LEARNING.md](LEARNING.md), with answer sketches you can open after trying them. Corrections and better answers are welcome.

## References

- Bonham-Carter, G. F. (1994). *Geographic Information Systems for Geoscientists: Modelling with GIS*. Pergamon.
  Standard reference for weights of evidence, the model implemented in `wofe.py`.
- Roberts, D. R., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*, 40(8), 913–929. https://doi.org/10.1111/ecog.02881
  Explains why random cross-validation inflates accuracy on spatial data; the basis for the block CV in `spatial_cv.py`.
- Meyer, H., & Pebesma, E. (2022). Machine learning-based global maps of ecological variables and the challenge of assessing them. *Nature Communications*, 13(1), 2208. https://doi.org/10.1038/s41467-022-29838-9
  Recent review of why random cross-validation overstates map accuracy and how to assess predictions in areas without training data; supports the spatial-CV design here.
- Ploton, P., et al. (2020). Spatial validation reveals poor predictive performance of large-scale ecological mapping models. *Nature Communications*, 11(1), 4540. https://doi.org/10.1038/s41467-020-18321-y
  Shows how much spatial autocorrelation inflates map accuracy; the motivating evidence for spatial validation.
- Chung, C. F., & Fabbri, A. G. (1999). Probabilistic prediction models for landslide hazard mapping. *Photogrammetric Engineering & Remote Sensing*, 65(12), 1389–1399.
  Although framed for landslides, this paper introduced the success-rate and prediction-rate curves computed in `curves.py`, now standard in mineral and hydrocarbon prospectivity.

Further references for the tutorial (real case studies, the conditional-independence test, exploration bias, area of applicability) are listed, each with a note, in [docs/tutorial.md](docs/tutorial.md#references).

## Citation and license

See [`CITATION.cff`](CITATION.cff). MIT-licensed.

---
Maintained by Michele Vittorio.
