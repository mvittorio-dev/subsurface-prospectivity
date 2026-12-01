# subsurface-prospectivity

**Machine-learning prospectivity mapping for oil and gas, geothermal, critical minerals and CO₂-storage screening, validated honestly with spatial block cross-validation.**

![CI](https://github.com/micvittorio-unh/subsurface-prospectivity/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

![demo](docs/figures/prospectivity.png)

## The problem this solves

Prospectivity models rank where in a basin or region a resource is most likely, so that limited seismic, drilling or field budgets go where they matter. ML models such as random forests and gradient boosting often report AUC > 0.95, and then fail in new acreage. The reason is **spatial autocorrelation**. With random cross-validation, a test cell's neighbours sit in the training set, so the model memorises local clusters instead of learning geology.

This repo shows the effect, measures it and fixes it:

```
GBM, geology only        random-CV AUC 0.975  |  spatial-CV AUC 0.881  |  optimism +0.094
RF + x/y coordinates     random-CV AUC 0.984  |  spatial-CV AUC 0.859  |  optimism +0.124
```

Adding coordinates looks better under random CV and is **worse** where it counts, in unexplored blocks.

## Features

| Module | Contents |
|---|---|
| `wofe` | **Weights of Evidence**: W+, W−, contrast, studentised contrast, posterior map. Still the transparent baseline regulators and geologists trust. |
| `spatial_cv` | `SpatialBlockKFold`, a **scikit-learn-compatible** splitter with an optional buffer zone, plus `compare_cv` to report the random-vs-spatial optimism gap |
| `curves` | **Success-rate / prediction-rate curves**: share of discoveries captured per share of area ranked, which matches how exploration budgets are spent |
| `synthetic` | A basin with gravity, magnetics, depth-to-basement, heat flow, faults and **clustered discoveries**, plus spatially smooth *noise* layers that fool random CV |

## Quick start

```bash
pip install -e ".[dev]"
python examples/demo.py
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
- **CO₂ storage** and **hydrogen** subsurface screening
- **Species distribution** and **landslide susceptibility** (the spatial-CV problem is identical)

## Free data to try

USGS National Geophysical Database (gravity and magnetics) · USGS MRDS / USMIN mineral occurrences · state geological survey well databases · NREL geothermal heat-flow maps · BGS / EGDI (Europe)

## References

- Bonham-Carter, G. F. (1994). *Geographic Information Systems for Geoscientists: Modelling with GIS*. Pergamon. — *Why here:* Standard reference for weights of evidence, the model implemented in `wofe.py`.
- Roberts, D. R., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*, 40(8), 913–929. https://doi.org/10.1111/ecog.02881 — *Why here:* Explains why random cross-validation inflates accuracy on spatial data; the basis for the block CV in `spatial_cv.py`.
- Ploton, P., et al. (2020). Spatial validation reveals poor predictive performance of large-scale ecological mapping models. *Nature Communications*, 11, 4540. https://doi.org/10.1038/s41467-020-18321-y — *Why here:* Shows how much spatial autocorrelation inflates map accuracy; the motivating evidence for spatial validation.
- Chung, C. F., & Fabbri, A. G. (1999). Probabilistic prediction models for landslide hazard mapping. *Photogrammetric Engineering & Remote Sensing*, 65(12), 1389–1399. — *Why here:* Although framed for landslides, this paper introduced the success-rate and prediction-rate curves computed in `curves.py`, now standard in mineral and hydrocarbon prospectivity.

## Citation and license

See [`CITATION.cff`](CITATION.cff). MIT-licensed.

---
Developed by **Michele Vittorio**, Center for Analytics, University of New Haven.
