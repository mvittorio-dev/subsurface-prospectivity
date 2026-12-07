# Technical notes

What the methods assume, how to validate a prospectivity map honestly, and how to turn it into a ranking for an exploration budget. Each section points to the code. Corrections are welcome as issues or pull requests.

To reproduce the numbers below: `pip install -e ".[dev]"`, then `python examples/demo.py` (synthetic basin) or `python examples/tutorial_nevada_gold.py` (real USGS data; walkthrough in [docs/tutorial.md](docs/tutorial.md)).

---

## 1. Weights of evidence

*Code:* `weights_of_evidence()`, `wofe_posterior()`, `threshold_scan()`, `best_threshold()` and `ci_ratio()` in [`wofe.py`](src/prospectivity/wofe.py).

- **Weights.** W+ is the log ratio of how often the evidence pattern (for example "near a fault") occurs at deposits versus elsewhere; W− is the same for its absence. The contrast C = W+ − W− measures how well the layer separates deposits from background. The studentised contrast divides C by its standard error; with few deposits a large C can still be noise.
- **Posterior.** The weights of each layer are added to the prior log-odds. This assumes the layers are **conditionally independent** given the deposits. Overlapping layers (gravity lows and deep basins, for example) count the same evidence twice and make the posterior overconfident.
- **Checking independence.** `ci_ratio` divides the observed number of deposits by the sum of posterior probabilities. Values well below 1 mean correlated layers are double-counting evidence and the posterior is inflated; merge or drop correlated layers (Agterberg & Cheng, 2002, give a formal test). The ranking can still be useful, but the probabilities should not be read literally.
- **Continuous layers.** `threshold_scan` computes weights for each cut-off (`below=True` for distance layers, "within d km"; `below=False` where high values are favourable) and `best_threshold` picks the one with the highest studentised contrast, subject to a minimum area fraction (default 2%) so that a tiny pattern with a few lucky deposits is not chosen. A threshold picked on the same deposits used for evaluation flatters the result; choose it within the cross-validation folds or on a separate set.
- **Why keep it.** Every weight can be read and challenged by a geologist, which makes it a useful baseline next to machine-learning models.

---

## 2. Validation: random against spatial cross-validation

*Code:* `SpatialBlockKFold` and `compare_cv()` in [`spatial_cv.py`](src/prospectivity/spatial_cv.py).

- **Why random CV overstates accuracy.** Deposits cluster and covariates are smooth in space. With random folds, a test cell's neighbours sit in the training set, so a model can score well by recognising local clusters rather than geology (Roberts et al., 2017; Ploton et al., 2020).
- **Spatial blocks.** Whole square blocks are assigned to folds, which mimics predicting in unexplored ground. The optional `buffer` removes training cells within that distance of the test blocks.
- **Coordinates as features** look excellent under random CV and fail on new blocks. In the Nevada tutorial, gradient boosting on coordinates alone drops from 0.83 to 0.66 AUC under 20 km block CV.

### Block size matters

Gradient boosting on the synthetic basin (`make_basin(100, seed=2)`, 1 km cells, all seven covariates):

| Block size | Random-CV AUC | Spatial-CV AUC | Optimism |
|---|---|---|---|
| 5 km | 0.989 | 0.944 | 0.045 |
| 10 km | 0.989 | 0.819 | 0.169 |
| 20 km | 0.989 | 0.707 | 0.282 |
| 40 km | 0.989 | 0.679 | 0.310 |

The estimate falls until the blocks are larger than the range of spatial autocorrelation, then flattens. Pick the block size from a variogram of the covariates or the model residuals, at or above the range. Blocks much larger than that leave fewer, less representative folds and make the estimate noisy and pessimistic.

### Feature selection with random CV is misleading

The synthetic basin includes two spatially smooth noise layers (`noise_smooth_1`, `noise_smooth_2`) with no link to deposits. Removing them, with 20 km blocks: random CV *falls* slightly (0.989 → 0.979) while spatial CV *rises* (0.707 → 0.736). Under random CV the noise layers look useful; under spatial CV they hurt. Spatial-CV scores vary a lot between folds here, so repeat over several `random_state` values before trusting differences of a few hundredths.

---

## 3. Ranking ground for a budget

*Code:* [`curves.py`](src/prospectivity/curves.py); `capture_table()` and `aggregate_blocks()` in [`ranking.py`](src/prospectivity/ranking.py); `spatial_cv_ensemble()` and `top_frequency()` in [`uncertainty.py`](src/prospectivity/uncertainty.py).

- **Success-rate curves and capture tables** answer the budget question: if we work the top x% of the area, what share of known deposits do we capture (Chung & Fabbri, 1999)? Lift = share captured ÷ share of area. In the Nevada tutorial, the honest models capture about a third of known producer cells in the top 10% of the area, a lift of about 3.4.
- **AUC is not enough.** It averages over all thresholds, including those no one would use; two models with the same AUC can differ a lot in the top 5-10%.
- **Success rate versus prediction rate.** Curves computed on the training deposits are optimistic. Use out-of-block predictions, or deposits found later, for a prediction-rate curve.
- **Uncertainty.** `spatial_cv_ensemble` repeats out-of-block prediction over shifted block layouts and gives a mean and standard deviation per cell. `top_frequency` reports how often each cell ranks in the top x%. Cells in the top 10% under almost every layout are robust targets; cells that get there only sometimes need more data before money is committed. `aggregate_blocks` carries both to lease or licence blocks.

---

## 4. Known limitations

- **Label bias.** Known deposits are where people have looked. In the Nevada tutorial, re-estimating weights on explored ground only shrinks every contrast by 13-55%. Part of any map reflects exploration history.
- **Area of applicability.** Predictions are unreliable where the covariates are unlike the training data (Meyer & Pebesma, 2022). Flag such areas before presenting a map.
- **Other resources.** The workflow transfers to geothermal favourability, critical minerals and CO₂ storage, but the evidence layers, the definition of a "deposit" and the cost of a false positive all change.

---

## References

See the [README](README.md#references): Bonham-Carter (1994), Roberts et al. (2017), Ploton et al. (2020), Meyer & Pebesma (2022) and Chung & Fabbri (1999). Case studies and the exploration-bias literature are in [docs/tutorial.md](docs/tutorial.md#references).
