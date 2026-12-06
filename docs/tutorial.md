# Tutorial: a prospectivity map you can defend, step by step

This tutorial walks through a complete prospectivity study on real public data, in the order a
geologist would do it: assemble evidence layers, build a weights-of-evidence baseline, train a
gradient-boosting model, test both honestly, turn the result into a ranked list of ground, and say
how sure you are. Every number and figure below comes from one script:

```bash
pip install -e ".[gis]"
python examples/tutorial_nevada_gold.py          # about 1 minute; --quick for a faster, smaller run
```

It writes the figures to `docs/figures/tutorial_*.png`, GIS files to
[`docs/sample_outputs/nevada_gold/`](sample_outputs/nevada_gold/), and all printed numbers to
`tutorial_results.json` in the same folder.

The example is gold in north-central Nevada, because the data are public and the geology is well
known. The same steps apply to a hydrocarbon play, a geothermal fairway or a lithium brine basin;
the [real cases](#real-cases-what-published-studies-did) section at the end shows how published
studies in those fields used them.

Contents

1. [The data and the question](#step-1-the-data-and-the-question)
2. [Weights of evidence: the transparent baseline](#step-2-weights-of-evidence-the-transparent-baseline)
3. [Gradient boosting](#step-3-gradient-boosting)
4. [Why random cross-validation lies, and how spatial blocks fix it](#step-4-why-random-cross-validation-lies)
5. [Reading success-rate and prediction-rate curves](#step-5-reading-success-rate-and-prediction-rate-curves)
6. [From probability to a drill or lease ranking](#step-6-from-probability-to-a-drill-or-lease-ranking)
7. [Uncertainty](#step-7-uncertainty)
8. [Honest limits: label bias and unexplored ground](#step-8-honest-limits-label-bias-and-unexplored-ground)
9. [Real cases: what published studies did](#real-cases-what-published-studies-did)
10. [Using the GIS outputs](#using-the-gis-outputs)

---

## Step 1. The data and the question

The question: in a 52,000 km² window of north-central Nevada, which ground is most like the ground
where gold has been produced?

That is a narrower question than "where is the gold", and the difference matters all the way
through. A model trained on known deposits learns what known deposits look like on the maps we
have. It cannot learn about deposit styles nobody has found, or about rocks nobody has looked at.

**Training sites.** From the USGS Mineral Resources Data System (MRDS) we take 537 records inside
the window that are producers or past producers, list gold first among their commodities and are
not placers. They fall in 254 of the 12,978 cells of a 2 km grid (2.0%). Another 969 MRDS gold
records (prospects, occurrences, minor producers) are kept aside; Step 8 uses them as a rough map
of where people have looked.

**Evidence layers.** Each is a hypothesis about what controls gold here. Carlin-type deposits, the
most important type in this window, are replacement bodies in carbonate-bearing sedimentary rocks,
commonly tied to high-angle faults (Muntean, 2020). So we build:

| Layer | Geological idea | Source |
|---|---|---|
| distance to Paleozoic carbonate | favourable host rock | USGS state geologic map compilation (SGMC) |
| distance to mapped fault | fluid pathways | SGMC |
| distance to intrusive rock | heat and fluid source for skarn, porphyry and some vein systems | SGMC |
| lithodiversity (map units per 5 x 5 km) | structurally and stratigraphically complex ground | SGMC, after Mihalasky & Bonham-Carter (2001) |
| young basin fill | cover: bedrock hidden under valley sediments | SGMC |
| Bouguer gravity and its horizontal gradient | basin depth; density boundaries such as range-front faults | NOAA GRAV2022 (beta) |
| magnetic anomaly at 4 km | deep, regional magnetic sources | NOAA EMAG2v3 |

![Study area](figures/tutorial_01_study_area.png)

*Figure 1. The study window on the simplified state geologic map. Yellow dots are the training
sites; grey dots are other MRDS gold records. UTM zone 11N, km.*

What to notice: the training sites are clustered in a handful of districts, mostly on exposed
bedrock, and many sit on or near blue (Paleozoic carbonate) ground. The large pale areas are valley
fill, where almost nothing is recorded. Both observations come back later: clustering in Step 4,
the empty valleys in Step 8.

![Evidence layers](figures/tutorial_02_evidence.png)

*Figure 2. The eight evidence layers on the 2 km grid, with training sites in black. Distance maps
use a reversed colour scale so that "close" is bright.*

Practical points when you prepare your own layers:

- Put everything on one grid in a metric, equal-area-enough projection (here UTM 11N, 2 km cells)
  so distances and areas mean something. Pick the cell size from your coarsest important layer and
  your location accuracy, not from what looks sharp.
- Turn lines and polygons into distances or densities. A fault is a line, but the model needs a
  value in every cell.
- Know each layer's real resolution. EMAG2v3 has a node every 2 arc-minutes (about 3.7 km) and is
  continued up to 4 km altitude, so it cannot see district-scale structure; resampling it to 2 km
  does not add detail.
- Keep a record of every choice (thresholds, rock groupings). The build script
  [`scripts/build_nevada_gold.py`](../scripts/build_nevada_gold.py) is that record for this sample.

## Step 2. Weights of evidence: the transparent baseline

Weights of evidence (WofE; Bonham-Carter, 1994) is the method many geological surveys and
regulators know, and it is the right place to start because every number can be read.

For a binary pattern B (for example "within 2 km of carbonate"):

- **W+** is the log of how much more often deposits fall inside B than the rest of the area does.
- **W−** is the same for outside B.
- **Contrast C = W+ − W−** measures the overall strength of the association.
- **Studentised C** is C divided by its standard error. Around 2 or more means the association is
  unlikely to be chance.

Continuous layers have to be cut into binary patterns first. `threshold_scan` tries a range of cut
points and `best_threshold` keeps the one with the largest studentised contrast:

```python
from prospectivity import threshold_scan, best_threshold, weights_of_evidence, wofe_posterior, ci_ratio
scan = threshold_scan(dist_carbonate_km, deposits, thresholds=range(0, 21, 2), below=True)
t = best_threshold(scan)       # 2 km here
```

![Weights of evidence](figures/tutorial_03_wofe.png)

*Figure 3. Left: studentised contrast against the distance cut-off. Middle: weights of the chosen
patterns. Right: the combined posterior probability.*

Results:

| Pattern | W+ | W− | C | studentised C | area |
|---|---|---|---|---|---|
| within 2 km of Paleozoic carbonate | 1.07 | −0.95 | 2.02 | 14.5 | 25% |
| a mapped fault crosses the cell | 0.71 | −0.68 | 1.39 | 10.5 | 33% |
| not young basin fill | 0.50 | −0.83 | 1.33 | 8.9 | 47% |
| lithodiversity ≥ 5 units per 5 x 5 km | 0.55 | −0.58 | 1.13 | 8.5 | 38% |
| within 16 km of intrusive rock | 0.13 | −0.69 | 0.83 | 4.2 | 78% |

How to read it. Carbonate is the strongest single control, as the Carlin-type model predicts: a
quarter of the area holds 180 of the 254 training cells. The carbonate curve in Figure 3 peaks
at 0 to 2 km and falls steadily, which says "on or right next to carbonate", not "somewhere in the
region". The intrusive pattern is weak and broad (78% of the area); it mostly says "not very far
from any intrusion", which is a gentle filter, not a target. The gravity gradient was tested and
dropped: its best contrast was negative and not significant, so at this resolution it carries no
useful signal for these deposits.

**The conditional-independence check.** WofE adds the weights as if the layers were independent
given the deposits. They are not: carbonate ridges are faulted, lithologically diverse and, by
definition, not basin fill. `ci_ratio` compares the number of deposit cells with the number the
posterior predicts. Here it is **0.50**: the posterior predicts about twice as many deposit cells as
exist, because correlated layers count the same evidence twice (Agterberg & Cheng, 2002, give a
formal test). The practical consequence: the *ranking* from WofE is still useful, as Step 5 shows,
but its probabilities should not be quoted as probabilities. Merging correlated patterns, dropping
one of each correlated pair, or using logistic regression would reduce the problem.

## Step 3. Gradient boosting

Gradient boosting (here scikit-learn's `HistGradientBoostingClassifier`) builds many small decision
trees, each correcting the previous ones. Unlike WofE it uses the continuous layers directly, finds
its own thresholds, and handles interactions such as "near a fault *and* on carbonate" without
being told. The price is that it can also learn things that are not geology, which is what Step 4
is about.

```python
from sklearn.ensemble import HistGradientBoostingClassifier
gbm = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_leaf_nodes=15,
                                     min_samples_leaf=40, l2_regularization=1.0)
```

The settings are deliberately conservative (small trees, at least 40 cells per leaf) because there
are only 254 positive cells. The map in Step 6 (Figure 6, left) is not the model fitted to all the
data; it is the average of out-of-block predictions, where every cell is scored by a model that
never saw its 20 km block. That is the closest thing to "what would this model have said before we
explored here".

## Step 4. Why random cross-validation lies

The usual way to test a model is to hide a random 20% of the cells, train on the rest and score the
hidden ones. With map data that test is far too easy. Deposits cluster in districts, and evidence
layers are smooth, so a hidden cell almost always has training cells, often from the same
district, a couple of kilometres away. The model gets credit for recognising the neighbourhood, not
the geology. In exploration you never get that help: the ground you want to predict is the ground
nobody has drilled.

Spatial block cross-validation hides whole squares of ground instead (here 20 x 20 km), and the
optional buffer removes training cells within 4 km of the hidden block so nothing leaks across the
edge (Roberts et al., 2017).

```python
from prospectivity import SpatialBlockKFold, compare_cv
cv = SpatialBlockKFold(coords_km, block_size=20, n_splits=5, buffer=4)
compare_cv(gbm, X, y, coords_km, block_size=20, buffer=4)
```

![Cross-validation](figures/tutorial_04_cross_validation.png)

*Figure 4. Left two panels: one fold of each scheme, zoomed in. Third: ROC AUC (1 = perfect
ranking, 0.5 = random) of four models under both schemes. Right: how the spatial-CV score of the
geology model changes with block size.*

| Model | random CV AUC | spatial-block CV AUC | optimism |
|---|---|---|---|
| weights of evidence | 0.776 | 0.766 | +0.010 |
| gradient boosting, geology layers | 0.831 | 0.767 | +0.063 |
| gradient boosting, geology + x/y coordinates | 0.848 | 0.765 | +0.084 |
| gradient boosting, x/y coordinates only | 0.829 | 0.663 | +0.166 |

What this means:

- **Under random CV, gradient boosting looks clearly better than WofE (0.831 against 0.776). Under
  spatial CV they are the same (0.767 against 0.766).** The apparent advantage was the flexible
  model memorising districts. On this data, the honest answer is that the extra complexity buys
  nothing in unexplored blocks.
- **A model that knows only the map coordinates scores 0.829 under random CV**, almost as well as
  the geology model. It knows nothing about rocks; it has learned where the districts are. Under
  spatial CV it drops to 0.663. If a model with coordinates as features scores well under random CV,
  that tells you nothing about new ground.
- WofE barely changes between the two schemes. With five binary layers it cannot memorise a
  district, which is one reason it has kept its place in practice.
- **Block size.** The right panel shows AUC falling as blocks grow from 2 km (where block CV is
  close to random CV) to about 10 km, then flattening; beyond 20 km there are so few blocks that
  the estimate gets noisy (the dip at 30 km). Choose a block at least as large as the spacing of
  your deposit clusters, and check that the score has stopped falling. Meyer & Pebesma (2022) and
  Ploton et al. (2020) show the same effect in large environmental mapping studies.

## Step 5. Reading success-rate and prediction-rate curves

AUC is one number. Exploration managers think in area: "if we only look at the best x% of the
ground, what share of what we are after do we cover?" Success-rate and prediction-rate curves
(Chung & Fabbri, 1999) answer exactly that. Rank all cells from most to least prospective, walk down
the list, and plot the share of area used against the share of known deposit cells captured.

- A **success-rate curve** scores the same cells the model was fitted on. It measures fit.
- A **prediction-rate curve** scores cells the model did not see (here, out-of-block). It measures
  what you can expect in new ground.

![Success-rate curves](figures/tutorial_05_success_rate.png)

*Figure 5. Dashed lines: success rate. Solid lines: prediction rate (out-of-block). Dotted green: a
single layer, distance to carbonate. Dotted black: random ranking.*

How to read it:

- The dashed grey curve (gradient boosting scored on its own training cells) captures 90% of deposit
  cells in 10% of the area. That is the number a careless report would quote, and it is meaningless
  for new ground.
- The honest curves (solid) capture about a third of the deposit cells in the top 10% of the area
  (5,190 km²): a lift of about 3.4 to 3.5 over random selection. In the top 5% the out-of-block WofE
  captures 22% (lift 4.5) and gradient boosting 13% (lift 2.6).
- The single carbonate-distance layer (green) is nearly as good as either model over the first 30%
  of the area. That is worth knowing: most of the skill comes from one well-understood control, and
  the models add modest refinements.
- The useful part of the curve is the steep start. Beyond about 40% of the area every curve gives
  little per km², which is where exploration money stops being well spent.

Use `capture_table` to get these numbers for your own map:

```python
from prospectivity import capture_table
capture_table(prob, deposits, fractions=(0.01, 0.05, 0.1, 0.2), cell_area_km2=4)
```

## Step 6. From probability to a drill or lease ranking

A probability map is not a decision. Land, permits and field crews work in blocks, claims or
licences, so the last step is to summarise the map over the units you can actually acquire or
visit. `aggregate_blocks` does this for square blocks (here 10 x 10 km, 5 x 5 cells):

```python
from prospectivity import aggregate_blocks
blocks = aggregate_blocks(prob_mean, block=5, deposits=deposits, sd=prob_sd, transform=transform)
```

![Ranking](figures/tutorial_06_ranking.png)

*Figure 6. Left: out-of-block gradient-boosting probability (mean of 20 block layouts), training
sites in cyan. Right: 10 x 10 km blocks ranked by mean probability. Cyan outline: top-15 block with
a known producer; green outline: top-15 block with no recorded producer.*

Top of the list (from `targets.gpkg`, layer `ranked_blocks_10km`):

| Rank | Mean prob. | SD | In top 10% (share of layouts) | Known producer cells | Any MRDS gold record | Basin fill share | Centre lon, lat |
|---|---|---|---|---|---|---|---|
| 1 | 0.121 | 0.057 | 0.79 | 1 | 6 | 0.20 | −116.07, 40.57 |
| 2 | 0.109 | 0.059 | 0.72 | 3 | 13 | 0.04 | −116.89, 40.39 |
| 3 | 0.106 | 0.087 | 0.57 | 2 | 13 | 0.44 | −117.25, 41.20 |
| 4 | 0.104 | 0.071 | 0.64 | 4 | 21 | 0.52 | −117.49, 40.84 |
| 5 | 0.100 | 0.066 | 0.58 | 0 | 0 | 0.40 | −117.37, 41.11 |
| 7 | 0.098 | 0.055 | 0.64 | 0 | 0 | 0.24 | −116.42, 40.30 |
| 8 | 0.095 | 0.039 | 0.45 | 0 | 0 | 0.28 | −115.95, 40.30 |

How to use such a table:

- **Blocks with known producers** (ranks 1 to 4) confirm the model reproduces known districts. They
  are brownfield ground: useful for extensions, usually already held.
- **Blocks with no MRDS record at all** (ranks 5, 7 and 8) are the interesting output: ground that
  looks like the producing districts on these maps but has no gold record. Each needs a geologist to
  check why. Possible answers: it was explored and found barren but never reported to MRDS; it is
  held and explored privately; the maps are wrong at this scale; or it really is under-explored.
- **Read the uncertainty columns before the probability.** Rank 3 has a high mean but also the
  highest spread (SD 0.087) and makes the top 10% in only 57% of layouts. Rank 1 is in the top 10%
  in 79% of layouts. When two blocks are close in mean, prefer the stable one.
- A mean probability of 0.12 means "about one cell in eight in this block is predicted to hold a
  recorded producer", given the training definition. It is not the chance of an economic discovery.
  Converting to economics needs grade-tonnage models and costs, which this package does not do.

The script also writes `top5pct_target_areas`: polygons around connected cells in the top 5% of the
area (69 patches, 2,260 km² in total), which is the more natural unit for field follow-up.

## Step 7. Uncertainty

Three kinds of uncertainty matter here, and they need different tools.

1. **Uncertainty in the weights.** WofE gives a standard error for each weight; the studentised
   contrast in Step 2 is that uncertainty in one number.
2. **Sensitivity to which ground was used for training.** `spatial_cv_ensemble` repeats the
   out-of-block prediction 20 times with the block grid shifted and blocks reassigned to folds.
   Each cell gets 20 predictions from models that never saw its neighbourhood. The spread (SD) shows
   where the prediction depends on what happened to be nearby; `top_frequency` shows how often a
   cell lands in the top 10% of the area.
3. **Uncertainty in the labels and the maps.** Not computed here, and usually the largest. See
   Step 8.

```python
from prospectivity import spatial_cv_ensemble, top_frequency
ens = spatial_cv_ensemble(gbm, X, y, coords_km, block_size=20, n_repeats=20, buffer=4)
freq = top_frequency(ens["predictions"], top=0.10)
```

![Uncertainty](figures/tutorial_07_uncertainty.png)

*Figure 7. Left: standard deviation of the 20 out-of-block predictions. Right: share of the 20
layouts in which each cell ranks in the top 10% of the area.*

What to notice: the spread is largest exactly where the probability is highest, around the known
districts. That is normal for presence data and is the reason to look at both maps. Only 146 cells
(about 1% of the area) are in the top 10% in every layout; 3,205 cells are in it in some layouts and
not others. The out-of-block AUC across layouts ranges from 0.73 to 0.77 (mean 0.749), so a
difference of 0.01 between two models is within the noise of the test itself.

If you will apply a model to a *different* region, also check whether the new region's evidence
values resemble the training data. Meyer & Pebesma (2021) describe an "area of applicability" for
exactly this; outside it the cross-validation score does not hold.

## Step 8. Honest limits: label bias and unexplored ground

Every prospectivity model trained on known deposits inherits the history of exploration. Deposits
are found where rock is exposed, where roads go, and where earlier discoveries attracted more work.
If an evidence layer correlates with *where people looked*, the model will rate it highly even if it
has nothing to do with *where gold is* (Coolbaugh et al., 2007).

The script splits the area by two facts: whether the cell is basin fill, and whether any MRDS gold
record (of any status) lies within 6 km, a crude "explored" footprint.

| Zone | Share of area | Share of training cells | Mean predicted probability |
|---|---|---|---|
| exposed bedrock, near a recorded site | 22% | 77% | 0.038 |
| exposed bedrock, no record within 6 km | 25% | 0% | 0.016 |
| basin fill, near a recorded site | 20% | 23% | 0.011 |
| basin fill, no record within 6 km | 33% | 0% | 0.005 |

Then, following Coolbaugh et al. (2007), it recomputes the weights using only explored ground. If
a pattern's contrast shrinks there, part of its strength came from exploration history rather than
from geology.

![Label bias](figures/tutorial_08_label_bias.png)

*Figure 8. Left: exposure and exploration footprint. Right: contrast of each pattern over the whole
area (grey) and over explored ground only (teal).*

Every contrast shrinks, by 13% (basin fill) to 55% (intrusive distance). Carbonate stays the
strongest control (C = 1.37), so that part of the model is robust. The intrusive and lithodiversity
patterns lose 40 to 55% of their strength: they partly mark the ranges where prospectors walked.

What this means in practice:

- **A third of the area is basin fill with no gold record nearby, and the model gives it the lowest
  scores.** That is partly sensible (deep bedrock under thick fill is hard to explore and mine) and
  partly circular: nobody found deposits there because nobody could see the rock. The map says
  little about concealed pediments and shallow cover. Treat low scores under cover as "unknown", not
  "barren".
- **Negatives are not real negatives.** A cell without a record is "not reported", not "tested and
  empty". This is why F1 scores and precision are poor guides in prospectivity work and why ranking
  measures (AUC, capture curves) are used instead.
- **The training set mixes deposit types.** MRDS producers include Carlin-type, epithermal vein,
  skarn and other gold. A model per deposit type, with its own evidence, would be sharper.
- **Coarse geophysics.** National grids (4 km magnetics, 1 arc-minute gravity) are fine for a
  regional screen and useless for drill targeting.
- **The model finds more of the same.** It ranks ground similar to past discoveries. A new deposit
  style, or a known style in a new setting, will score low.

## Real cases: what published studies did

Short summaries of published studies, chosen to cover minerals, geothermal, oil and gas and CO₂
storage. Each reference was checked against Crossref or the publisher; full citations are in the
[reference list](#references).

**Gold in the Nevada Great Basin, weights of evidence (Mihalasky, 2001).** A USGS study of 2,690
gold-silver occurrences across the Nevada Great Basin, using structural, geochemical, magnetic,
gravity and lithological evidence. The weights-of-evidence maps predicted about 70% of known
occurrences (83% of sediment-hosted, 60% of volcanic-hosted), and in blind tests found 10 of 12
sediment-hosted and 5 of 5 volcanic-hosted occurrences. Geology (lithology, structure, terrane) was
the strongest predictor, then geochemistry, then geophysics. *What it means here:* the same region
and method as Step 2, at a larger scale, and the same lesson: mapped geology does most of the work.

**Lithodiversity (Mihalasky & Bonham-Carter, 2001).** Using about 5,500 metallic mineral sites in
Nevada, the authors counted distinct map units in square neighbourhoods and found that mineral sites
become more common as lithodiversity rises, with 5 x 5 km neighbourhoods on 1:500,000 maps working
best. *What it means here:* it is the origin of the `lithodiversity_5km` layer. Step 8 also shows the
measure is partly an exploration-footprint signal in this window, a reminder to test even
well-established layers for bias.

**Exploration bias in Nevada geothermal (Coolbaugh et al., 2007).** Geothermal systems are found
where people drilled and where hot springs are visible. The authors built a degree-of-exploration
map, computed weights of evidence on all ground and on explored ground only, and used the difference
to measure how much each evidence layer correlated with exploration; the explored-ground weights
were then used to estimate undiscovered systems. *What it means here:* Step 8 applies the same idea
to gold.

**Geothermal favourability in the western US, nine models compared (Mordensky et al., 2023).**
USGS and university authors rebuilt the 2008 USGS geothermal favourability maps (weights of evidence
and logistic regression with expert input) and compared them with seven newer approaches including
XGBoost, support-vector machines designed for presence-only data, and a neural network. Newer
methods could beat the expert-guided ones, but all F1 scores stayed below 0.10 and did not improve
with model complexity, which the authors attribute to the limits of the input features. *What it
means here:* the same finding as Step 4, from an independent dataset: a more complex model does not
fix weak evidence.

**Nevada geothermal play fairway with machine learning (Smith et al., 2023).** Starting from the
Nevada geothermal play fairway analysis, the authors tested machine-learning methods using known
geothermal systems and known unsuccessful drill sites as training data. Bayesian probabilistic
neural networks produced favourability maps with confidence intervals, and principal component
analysis with k-means clustering revealed structural-hydrological domains. *What it means here:*
using documented failures as true negatives is the cleanest answer to the "negatives are not
negatives" problem in Step 8, when such records exist. The confidence intervals play the role of
Step 7.

**Critical minerals: sediment-hosted zinc-lead (Lawley et al., 2022).** Geological surveys of
Canada, the US and Australia combined public geoscience data on a continental grid to map potential
for Mississippi Valley-type and clastic-dominated Zn-Pb deposits and the critical raw materials
they can contain. Gradient boosting clearly outperformed weights of evidence
and reduced the search space by more than 94%. *What it means here:* at continental scale, with many
layers (including tomography and satellite gravity) and many deposits, gradient boosting did beat
WofE. In our 52,000 km² window, with few layers and one deposit population, it did not. The method
choice depends on the data, and only spatial validation tells you which case you are in.

**Oil: Bakken well productivity, play-wide against sub-area models (Attanasi et al., 2020).** USGS
authors used random forests on 7,311 horizontal Bakken wells (first production 2010 to 2017) in
nine sub-areas of North Dakota. Water cut and early gas production were the strongest predictors,
and the importance of completion variables differed between sub-areas. Sub-area models explained 50%
to 82% of test variation, the play-wide model 73%. *What it means here:* in a producing play the
"deposit" is a well's productivity, but the same spatial issues apply: relationships change across
a play, and a model fitted in one area transfers imperfectly to another. Testing by sub-area is
the oil-and-gas version of spatial block cross-validation.

**CO₂ storage: screening and ranking basins (Bachu, 2003).** A knowledge-driven method: 15 criteria,
each split into classes, are scored, weighted by importance and summed into a ranking, illustrated
for Canadian basins and the Alberta basin. The geothermal regime is singled out as one of the most
important criteria: warm basins rank lower because they hold less CO₂ and the CO₂ is more buoyant. *What it
means here:* when there are no "deposits" to learn from, as with storage sites before injection
starts, prospectivity is an expert-weighted score. WofE sits between that and machine learning:
the structure is expert-chosen, the weights are learned.

## Using the GIS outputs

Files in [`docs/sample_outputs/nevada_gold/`](sample_outputs/nevada_gold/), all EPSG:32611 (UTM 11N):

| File / layer | Contents |
|---|---|
| `prospectivity.tif` | bands `gbm_oob_mean`, `gbm_oob_sd`, `gbm_top10_frequency`, `wofe_posterior_insample`, `wofe_oob`; 2 km cells, NaN outside the data |
| `targets.gpkg` / `ranked_blocks_10km` | every 10 x 10 km block with rank, mean and max probability, SD, top-10% frequency, known producer cells, all MRDS gold records, basin-fill share, centre lon/lat |
| `targets.gpkg` / `top5pct_target_areas` | polygons of connected cells in the top 5% of the area, with area in km² |
| `targets.gpkg` / `training_sites` | the 537 MRDS training sites with their MRDS links |
| `tutorial_results.json` | every number printed by the script |

In QGIS or ArcGIS Pro, add `prospectivity.tif` and style band 1 with a sequential colour ramp, then
add `ranked_blocks_10km` and label by `rank`. In Python:

```python
import geopandas as gpd, rasterio
blocks = gpd.read_file("docs/sample_outputs/nevada_gold/targets.gpkg", layer="ranked_blocks_10km")
print(blocks.head(10)[["rank", "mean_prob", "mean_sd", "top10_frequency", "mrds_gold_records"]])
with rasterio.open("docs/sample_outputs/nevada_gold/prospectivity.tif") as src:
    print(src.descriptions)
```

To run the same workflow on your own area: build an evidence GeoTIFF and a points file like those in
[`data/nevada_gold/`](../data/nevada_gold/) (the build script shows how from public services), then
point `load_nevada_gold(path=...)` at your folder or adapt the first block of the tutorial script.

## References

- Agterberg, F. P., & Cheng, Q. (2002). Conditional independence test for weights-of-evidence modeling. *Natural Resources Research*, 11(4), 249–255. https://doi.org/10.1023/A:1021193827501
  The formal version of the conditional-independence check in Step 2.
- Attanasi, E. D., Freeman, P. A., & Coburn, T. C. (2020). Well predictive performance of play-wide and subarea Random Forest models for Bakken productivity. *Journal of Petroleum Science and Engineering*, 191, 107150. https://doi.org/10.1016/j.petrol.2020.107150
  Oil-and-gas real case: how well a model transfers across sub-areas of a play.
- Bachu, S. (2003). Screening and ranking of sedimentary basins for sequestration of CO2 in geological media in response to climate change. *Environmental Geology*, 44(3), 277–289. https://doi.org/10.1007/s00254-003-0762-9
  CO₂-storage real case: a knowledge-driven, weighted-criteria ranking.
- Bonham-Carter, G. F. (1994). *Geographic Information Systems for Geoscientists: Modelling with GIS*. Pergamon.
  Standard reference for weights of evidence (Step 2).
- Chung, C. F., & Fabbri, A. G. (1999). Probabilistic prediction models for landslide hazard mapping. *Photogrammetric Engineering & Remote Sensing*, 65(12), 1389–1399.
  Source of the success-rate and prediction-rate curves (Step 5).
- Coolbaugh, M. F., Raines, G. L., & Zehner, R. E. (2007). Assessment of exploration bias in data-driven predictive models and the estimation of undiscovered resources. *Natural Resources Research*, 16(2), 199–207. https://doi.org/10.1007/s11053-007-9037-6
  The explored-ground-only comparison in Step 8.
- Lawley, C. J. M., McCafferty, A. E., Graham, G. E., Huston, D. L., Kelley, K. D., Czarnota, K., Paradis, S., Peter, J. M., Hayward, N., Barlow, M., Emsbo, P., Coyan, J., San Juan, C. A., & Gadd, M. G. (2022). Data–driven prospectivity modelling of sediment–hosted Zn–Pb mineral systems and their critical raw materials. *Ore Geology Reviews*, 141, 104635. https://doi.org/10.1016/j.oregeorev.2021.104635
  Critical-minerals real case where gradient boosting beat weights of evidence.
- Meyer, H., & Pebesma, E. (2021). Predicting into unknown space? Estimating the area of applicability of spatial prediction models. *Methods in Ecology and Evolution*, 12(9), 1620–1633. https://doi.org/10.1111/2041-210X.13650
  How to tell where a model's validation score still applies (Step 7).
- Meyer, H., & Pebesma, E. (2022). Machine learning-based global maps of ecological variables and the challenge of assessing them. *Nature Communications*, 13(1), 2208. https://doi.org/10.1038/s41467-022-29838-9
  Why random cross-validation overstates map accuracy (Step 4).
- Mihalasky, M. J. (2001). *Mineral potential modelling of gold and silver mineralization in the Nevada Great Basin: A GIS-based analysis using weights of evidence*. U.S. Geological Survey Open-File Report 01-291. https://doi.org/10.3133/ofr01291
  Real case in the same region and with the same baseline method.
- Mihalasky, M. J., & Bonham-Carter, G. F. (2001). Lithodiversity and its spatial association with metallic mineral sites, Great Basin of Nevada. *Natural Resources Research*, 10(3), 209–226. https://doi.org/10.1023/A:1012569225111
  Origin of the lithodiversity evidence layer.
- Mordensky, S. P., Lipor, J. J., DeAngelo, J., Burns, E. R., & Lindsey, C. R. (2023). When less is more: How increasing the complexity of machine learning strategies for geothermal energy assessments may not lead toward better estimates. *Geothermics*, 110, 102662. https://doi.org/10.1016/j.geothermics.2023.102662
  Geothermal real case: complexity does not fix weak evidence.
- Muntean, J. L. (2020). Carlin-type gold deposits in Nevada: Geologic characteristics, critical processes, and exploration. In *Geology of the World's Major Gold Deposits and Provinces* (SEG Special Publication 23, pp. 775–795). Society of Economic Geologists. https://doi.org/10.5382/SP.23.36
  Geological basis for choosing carbonate, faults and intrusions as evidence.
- Ploton, P., et al. (2020). Spatial validation reveals poor predictive performance of large-scale ecological mapping models. *Nature Communications*, 11(1), 4540. https://doi.org/10.1038/s41467-020-18321-y
  Evidence of how much spatial autocorrelation inflates map accuracy (Step 4).
- Roberts, D. R., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*, 40(8), 913–929. https://doi.org/10.1111/ecog.02881
  Basis of the block cross-validation with buffers (Step 4).
- Smith, C. M., Faulds, J. E., Brown, S., Coolbaugh, M., DeAngelo, J., Glen, J. M., Burns, E. R., Siler, D. L., Treitel, S., Mlawsky, E., Fehler, M., Gu, C., & Ayling, B. F. (2023). Exploratory analysis of machine learning techniques in the Nevada geothermal play fairway analysis. *Geothermics*, 111, 102693. https://doi.org/10.1016/j.geothermics.2023.102693
  Geothermal real case using documented failed wells as negatives and maps with confidence intervals.

Data sources (MRDS, SGMC, GRAV2022, EMAG2v3, Natural Earth) are cited with their licences in
[`data/nevada_gold/README.md`](../data/nevada_gold/README.md).
