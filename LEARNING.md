# Learning with subsurface-prospectivity

These are the questions and exercises I use when teaching with this repo. They are meant for students, but anyone learning prospectivity mapping, or spatial machine learning in general, is welcome to use them. Each question points to the code where the idea lives. The answer sketches are short and deliberately incomplete: try first, then open them. If you find a better answer or a mistake, please open an issue or a pull request.

**Before you start:** `pip install -e ".[dev]"`, then run `python examples/demo.py` (synthetic basin) and `python examples/tutorial_nevada_gold.py` (real USGS data; the walkthrough is in [docs/tutorial.md](docs/tutorial.md)).

**Levels:** ● foundations · ●● working with the code · ●●● open-ended

---

## 1. Weights of evidence

### 1.1 ● What do W+, W− and the contrast C mean, and what does conditional independence assume?

*Look at:* `weights_of_evidence()`, `wofe_posterior()` and `ci_ratio()` in [`src/prospectivity/wofe.py`](src/prospectivity/wofe.py).

<details><summary>Answer sketch</summary>

- **W+** is the log of how much more likely the evidence pattern (for example "near a fault") is at deposits than elsewhere. **W−** is the same for the absence of the pattern. **C = W+ − W−** measures how strongly the layer separates deposits from non-deposits. The *studentised* C divides by its standard error: with few deposits, a large C can still be noise.
- **The posterior** adds the weights of each layer to the prior log-odds. That is only valid if the layers are *conditionally independent* given the deposits. Gravity lows and deep basins, for example, often overlap, so their evidence is counted twice and the posterior is too confident.
- **The check.** `ci_ratio` compares the sum of posterior probabilities with the observed number of deposits. Values well below 1 (Bonham-Carter suggests about 0.85) signal a violation.
- **Why it is still used.** It is transparent: a geologist can read and challenge every weight.
</details>

### 1.2 ●● Thresholds for continuous layers

With `threshold_scan()` and `best_threshold()`, find the distance to fault that maximises the studentised contrast on the synthetic basin. Why does `best_threshold` require a minimum area fraction? What happens to the contrast if you pick the threshold on the same deposits you then use to evaluate?

---

## 2. Why random cross-validation lies on maps

### 2.1 ● Why does random k-fold cross-validation overstate the accuracy of a prospectivity map?

*Look at:* `SpatialBlockKFold` and `compare_cv()` in [`spatial_cv.py`](src/prospectivity/spatial_cv.py).

<details><summary>Answer sketch</summary>

- **Neighbours leak.** Deposits cluster, and covariates are smooth in space. With random folds, a test cell's neighbours are in the training set, so the model can score well by memorising local clusters instead of learning the geology.
- **The real question in exploration** is how the model does in *unexplored* ground. Spatial blocks held out together, at least as large as the autocorrelation range, mimic that. A buffer removes training cells right next to the test blocks.
- **Coordinates as features** look excellent under random CV, because they let the model memorise location, and fail on new blocks. In the Nevada tutorial, gradient boosting on coordinates alone drops from 0.83 to 0.66 AUC under spatial CV.
- **Smooth noise layers** in the synthetic basin (`noise_smooth_1`, `noise_smooth_2`) have no link to deposits but can still help under random CV.
</details>

### 2.2 ●● How big should the blocks be?

```python
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from prospectivity import compare_cv, make_basin

B = make_basin(100, seed=2)
cov, D = B["covariates"], B["deposits"]
X = np.column_stack([cov[k].ravel() for k in cov]); y = D.ravel().astype(int)
gb = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, random_state=0)
for bs in (5, 10, 20, 40):       # block size in km (1 km cells)
    r = compare_cv(gb, X, y, B["coords"], block_size=bs)
    print(bs, round(r["random_auc"], 3), round(r["spatial_auc"], 3), round(r["optimism"], 3))
```

Random CV gives 0.989 every time. Spatial CV gives 0.944, 0.819, 0.707 and 0.679 for 5, 10, 20 and 40 km blocks. Why does the estimate keep falling, and why does it flatten out? How would you pick a block size for a real basin? (Hint: estimate the range of spatial autocorrelation of the residuals or covariates with a variogram.) What is the cost of blocks that are too large?

### 2.3 ●● Drop the noise

Remove `noise_smooth_1` and `noise_smooth_2` from the features and rerun the exercise above. With 20 km blocks, random CV *falls* slightly (0.989 → 0.979) while spatial CV *rises* (0.707 → 0.736). What does that tell you about feature selection done with random CV? (Spatial-CV scores vary a lot between folds here, so repeat with several `random_state` values before you trust a difference of 0.03.)

---

## 3. Ranking ground for a budget

### 3.1 ● Why use success-rate curves and capture tables instead of AUC alone?

*Look at:* [`curves.py`](src/prospectivity/curves.py) and `capture_table()` in [`ranking.py`](src/prospectivity/ranking.py).

<details><summary>Answer sketch</summary>

- **Budgets buy area.** Exploration money pays for a share of the ground (seismic, sampling, licences), so the useful question is: if we work the top x% of the area, what share of deposits do we capture? That is the success-rate curve (Chung & Fabbri, 1999).
- **AUC averages over all thresholds**, including those no one would use. Two models with the same AUC can differ a lot in the top 5-10%.
- **Lift** = share captured ÷ share of area. In the Nevada tutorial, the honest models capture about a third of known producers in the top 10% of the area, a lift of about 3.4.
- **Success rate versus prediction rate.** A success-rate curve on the training deposits is optimistic. Use out-of-block predictions, or deposits found later, for a prediction-rate curve.
</details>

### 3.2 ●● Uncertainty for decision makers

With `spatial_cv_ensemble()` and `top_frequency()`, find cells that rank in the top 10% in almost every block layout, and cells that do only sometimes. How would you present the two groups to a manager choosing licence blocks with `aggregate_blocks()`?

---

## 4. Going further

- ●●● **Label bias.** Known deposits are where people have looked. The tutorial re-estimates weights on explored ground only and finds contrasts shrink by 13-55%. Explain why, and propose a way to account for exploration effort.
- ●●● **Area of applicability.** Meyer & Pebesma (2022) argue predictions should not be trusted where the covariates are unlike the training data. Sketch how you would flag such areas on a prospectivity map.
- ●●● **Another resource.** Adapt the workflow to geothermal favourability or CO₂ storage. Which evidence layers change, what counts as a "deposit", and what does a false positive cost?

## Further reading

The references in the [README](README.md#references): Bonham-Carter (1994) on weights of evidence, Roberts et al. (2017), Ploton et al. (2020) and Meyer & Pebesma (2022) on spatial validation, and Chung & Fabbri (1999) on success-rate curves. Case studies and the exploration-bias literature are in [docs/tutorial.md](docs/tutorial.md#references).
