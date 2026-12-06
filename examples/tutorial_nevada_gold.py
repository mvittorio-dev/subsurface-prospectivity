"""Step-by-step prospectivity tutorial on real public data: gold in north-central Nevada.

    python examples/tutorial_nevada_gold.py            # figures -> docs/figures, GIS -> docs/sample_outputs/nevada_gold
    python examples/tutorial_nevada_gold.py --quick    # fewer repeats, writes to a temp folder (CI)

Read docs/tutorial.md alongside this script; the step numbers match. Data: data/nevada_gold
(USGS MRDS, USGS SGMC, NOAA GRAV2022 beta, NOAA EMAG2v3, Natural Earth; see its README).
Needs: pip install -e ".[gis]"
"""
import argparse
import json
import pathlib
import tempfile

import matplotlib

matplotlib.use("Agg")
import geopandas as gpd
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.patches import Patch, Rectangle
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from prospectivity import (SpatialBlockKFold, aggregate_blocks, best_threshold, capture_table, ci_ratio,
                           spatial_cv_ensemble, success_rate_curve, threshold_scan, top_frequency,
                           weights_of_evidence, wofe_posterior)
from prospectivity.datasets import load_nevada_gold
from prospectivity.geoout import polygons_from_labels, write_geotiff, write_vector
from prospectivity.ranking import blocks_geodataframe

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="fewer repeats, outputs to a temp folder")
args = ap.parse_args()
ROOT = pathlib.Path(__file__).resolve().parents[1]
if args.quick:
    OUT = FIG = pathlib.Path(tempfile.mkdtemp())
else:
    OUT, FIG = ROOT / "docs" / "sample_outputs" / "nevada_gold", ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
N_REPEATS = 3 if args.quick else 20
ITER = 80 if args.quick else 250
BLOCK_KM, BUFFER_KM = 20, 4
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10})
threadpool_limits(1)   # ~13,000 cells: one thread is faster than paying OpenMP start-up on every fit
results = {}

# ---------------------------------------------------------------------------------------
# Step 1. Load the evidence layers and the training sites
# ---------------------------------------------------------------------------------------
D = load_nevada_gold()
ev, T, CRS, shape = D["evidence"], D["transform"], D["crs"], D["shape"]
dep = D["deposits"]
valid = np.all([np.isfinite(v) for v in ev.values()], axis=0)
cell_km2 = (T.a / 1000) ** 2
EXT = (T.c / 1e3, (T.c + shape[1] * T.a) / 1e3, (T.f + shape[0] * T.e) / 1e3, T.f / 1e3)   # km
base = {n: gpd.read_file(D["path"] / "basemap.gpkg", layer=n).to_crs(CRS)
        for n in ["state_lines", "roads", "towns", "lakes", "states_west"]}
units = gpd.read_parquet(D["path"] / "sgmc_units.parquet")
faults = gpd.read_parquet(D["path"] / "sgmc_faults.parquet")
print(f"Step 1: grid {shape[0]} x {shape[1]} cells of {T.a / 1000:.0f} km ({valid.sum() * cell_km2:,.0f} km2), "
      f"{len(D['sites'])} training sites in {dep.sum()} cells ({dep[valid].mean():.1%} of cells)")
results["grid"] = {"rows": shape[0], "cols": shape[1], "cell_km": T.a / 1000, "training_sites": len(D["sites"]),
                   "positive_cells": int(dep.sum()), "positive_share": float(dep[valid].mean()),
                   "all_mrds_gold_records": len(D["all_sites"])}


def km(gdf):
    return gdf.set_geometry(gdf.geometry.scale(1e-3, 1e-3, origin=(0, 0)))


def basemap(ax, roads=True, labels=True, color="0.15"):
    """Natural Earth reference layers, scale bar and north arrow on a km-axis map."""
    km(base["lakes"]).plot(ax=ax, color="#a6cee3", lw=0)
    if roads:
        km(base["roads"]).plot(ax=ax, color=color, lw=0.6, alpha=0.6)
    km(base["state_lines"]).plot(ax=ax, color=color, lw=1.0, ls="--")
    t = km(base["towns"])
    t.plot(ax=ax, color="white", edgecolor="black", markersize=22, marker="s", zorder=6)
    if labels:
        for g, n in zip(t.geometry, t["name"]):
            if EXT[0] < g.x < EXT[1] and EXT[2] < g.y < EXT[3]:
                ax.annotate(n, (g.x, g.y), xytext=(4, 4), textcoords="offset points", fontsize=8, zorder=7,
                            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    ax.set_xlim(EXT[0], EXT[1]); ax.set_ylim(EXT[2], EXT[3]); ax.set_aspect("equal")
    ax.set_xlabel("easting (km, UTM 11N)"); ax.set_ylabel("northing (km)")
    x0, y0 = EXT[0] + 8, EXT[2] + 8
    ax.add_patch(Rectangle((x0 - 4, y0 - 4), 58, 16, fc="white", ec="none", alpha=0.85, zorder=7))
    ax.add_patch(Rectangle((x0, y0), 50, 2.5, fc="black", ec="black", zorder=8))
    ax.add_patch(Rectangle((x0 + 25, y0), 25, 2.5, fc="white", ec="black", zorder=8))
    ax.text(x0 + 25, y0 + 5, "50 km", ha="center", fontsize=8, zorder=8,
            bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))
    ax.annotate("N", xy=(EXT[1] - 10, EXT[3] - 8), xytext=(EXT[1] - 10, EXT[3] - 30), ha="center", fontsize=10,
                arrowprops=dict(arrowstyle="-|>", color="black"), zorder=8,
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))


def show(ax, arr, cmap, title, label, norm=None, vmin=None, vmax=None):
    im = ax.imshow(np.where(valid, arr, np.nan), extent=EXT, cmap=cmap, norm=norm, vmin=vmin, vmax=vmax,
                   interpolation="nearest")
    ax.set_title(title)
    plt.colorbar(im, ax=ax, shrink=0.8, label=label)
    return im


# Figure 1: study area on the state geologic map
LITH = {"young basin fill": "#f2e6c9", "volcanic": "#e6a0a0", "intrusive": "#d7301f",
        "Paleozoic carbonate": "#6baed6", "other sedimentary/metamorphic": "#b8b8b8"}
fig = plt.figure(figsize=(11, 10))
ax = fig.add_axes([0.07, 0.07, 0.72, 0.86])
km(units).plot(ax=ax, color=units["lith_group"].map(LITH), lw=0)
km(faults).plot(ax=ax, color="black", lw=0.25, alpha=0.6)
basemap(ax)
other = D["all_sites"][~D["all_sites"].index.isin(D["sites"].index)]
ax.scatter(other.geometry.x / 1e3, other.geometry.y / 1e3, s=5, c="0.35", zorder=4,
           label=f"other MRDS gold records ({len(other)})")
ax.scatter(D["sites"].geometry.x / 1e3, D["sites"].geometry.y / 1e3, s=16, c="#ffd700", edgecolor="black",
           lw=0.5, zorder=5, label=f"training sites: gold producers ({len(D['sites'])})")
handles = [Patch(fc=c, ec="0.4", label=k) for k, c in LITH.items()]
handles += [plt.Line2D([], [], color="black", lw=0.6, label="mapped faults (SGMC)")]
h2, l2 = ax.get_legend_handles_labels()
ax.legend(handles=handles + h2, loc="upper left", bbox_to_anchor=(1.01, 0.6), fontsize=8, frameon=False)
ax.set_title("Study area: north-central Nevada, state geologic map (USGS SGMC) and MRDS gold sites")
ins = fig.add_axes([0.80, 0.68, 0.18, 0.25])
km(base["states_west"]).plot(ax=ins, color="0.92", edgecolor="0.5", lw=0.5)
km(base["states_west"][base["states_west"].name == "Nevada"]).plot(ax=ins, color="0.75", edgecolor="0.3", lw=0.6)
ins.add_patch(Rectangle((EXT[0], EXT[2]), EXT[1] - EXT[0], EXT[3] - EXT[2], fc="none", ec="#d7301f", lw=1.5))
ins.set_xlim(-200, 1100); ins.set_ylim(3500, 5500); ins.set_xticks([]); ins.set_yticks([])
ins.set_xlabel(""); ins.set_ylabel("")
ins.set_title("location (UTM 11N)", fontsize=8)
fig.text(0.07, 0.015, "Sources: USGS SGMC (Horton et al., 2017), USGS MRDS, Natural Earth. Public domain.",
         fontsize=7, color="0.3")
fig.savefig(FIG / "tutorial_01_study_area.png", dpi=130); plt.close(fig)

# Figure 2: the evidence layers
SPEC = [("bouguer_mgal", "viridis", "Bouguer gravity (GRAV2022 beta)", "mGal", None),
        ("bouguer_hgm_mgal_per_km", "magma", "Gravity horizontal gradient", "mGal/km", None),
        ("mag_anomaly_nT", "RdBu_r", "Magnetic anomaly, 4 km (EMAG2v3)", "nT", "div"),
        ("dist_fault_km", "viridis_r", "Distance to mapped fault", "km", None),
        ("dist_carbonate_km", "viridis_r", "Distance to Paleozoic carbonate", "km", None),
        ("dist_intrusive_km", "viridis_r", "Distance to intrusive rock", "km", None),
        ("lithodiversity_5km", "magma", "Lithodiversity (units per 5x5 km)", "count", None),
        ("young_basin_fill", ListedColormap(["#ffffff", "#c8a165"]), "Young basin fill (cover)", "0 = no, 1 = yes", None)]
fig, axs = plt.subplots(2, 4, figsize=(17, 9.5))
for a, (k, cm, t, u, d) in zip(axs.flat, SPEC):
    v = ev[k]
    norm = TwoSlopeNorm(0, np.nanmin(v), np.nanmax(v)) if d == "div" else None
    show(a, v, cm, t, u, norm=norm)
    basemap(a, roads=False, labels=False)
    a.scatter(D["sites"].geometry.x / 1e3, D["sites"].geometry.y / 1e3, s=2, c="black", zorder=5)
    a.set_xlabel(""); a.set_ylabel("")
fig.suptitle("Step 1. Evidence layers on a 2 km grid (UTM 11N, km). Black dots: training sites", y=0.995)
fig.tight_layout(); fig.savefig(FIG / "tutorial_02_evidence.png", dpi=110); plt.close(fig)

# ---------------------------------------------------------------------------------------
# Step 2. Weights of evidence: binarise each layer at its best threshold, then combine
# ---------------------------------------------------------------------------------------
SCANS = {"dist_fault_km": (np.arange(0, 12.1, 2), True), "dist_carbonate_km": (np.arange(0, 20.1, 2), True),
         "dist_intrusive_km": (np.arange(0, 20.1, 2), True), "lithodiversity_5km": (np.arange(2, 12.1, 1), False),
         "bouguer_hgm_mgal_per_km": (np.round(np.arange(0.4, 3.01, 0.2), 1), False)}
MIN_STUD_C = 2.0   # keep a pattern only if its contrast is about two standard errors from zero


def choose_patterns(V, d, mask=None):
    """Pick each layer's best threshold; drop layers whose best studentised contrast is < 2.

    Returns rules {pattern name: (layer, below, threshold)}, the scans, and dropped layers.
    """
    rules, sc, dropped = {}, {}, []
    for k, (th, below) in SCANS.items():
        sc[k] = threshold_scan(V[k], d, th, below=below, mask=mask)
        t = best_threshold(sc[k])
        if sc[k].loc[t, "studentized_C"] < MIN_STUD_C:
            dropped.append(k)
            continue
        rules[f"{k} {'<=' if below else '>='} {t:g}"] = (k, below, t)
    rules["not young basin fill"] = ("young_basin_fill", True, 0.5)
    return rules, sc, dropped


def apply_rules(V, rules):
    return {n: (V[k] <= t) if below else (V[k] >= t) for n, (k, below, t) in rules.items()}


rules, scans, dropped = choose_patterns(ev, dep, valid)
evidence = apply_rules(ev, rules)
print("dropped (no significant association):", dropped)
W = weights_of_evidence({k: v[valid] for k, v in evidence.items()}, dep[valid])
post = np.full(shape, np.nan)
post[valid] = wofe_posterior({k: v[valid] for k, v in evidence.items()}, W, dep[valid])
ci = ci_ratio(post[valid], dep[valid])
print("\nStep 2: weights of evidence (W+, W-, contrast C, studentised C)")
print(W.round(2).to_string())
print(f"conditional-independence ratio (observed / predicted deposit cells): {ci:.2f}")
results["wofe"] = {"weights": W.round(3).reset_index().to_dict("records"), "ci_ratio": ci, "dropped": dropped}

fig, axs = plt.subplots(1, 3, figsize=(17, 5.6), gridspec_kw={"width_ratios": [1, 1, 1.1]})
for k in ["dist_fault_km", "dist_carbonate_km", "dist_intrusive_km"]:
    s = scans[k]
    axs[0].plot(s.index, s["studentized_C"], "o-", ms=3, label=k.replace("_km", "").replace("_", " "))
axs[0].set_xlabel("pattern = cells within this distance (km); 0 = a fault or the unit is in the cell"); axs[0].set_ylabel("studentised contrast C / s(C)")
axs[0].axhline(2, color="0.5", ls=":", lw=0.8); axs[0].text(0.3, 2.2, "about 2: weak but significant", fontsize=7, color="0.4")
axs[0].legend(fontsize=8); axs[0].set_title("Threshold scan: where does the association peak?")
Wp = W.sort_values("C")
y = np.arange(len(Wp))
axs[1].barh(y + 0.2, Wp["W+"], 0.4, color="#1b7837", label="W+ (inside pattern)")
axs[1].barh(y - 0.2, Wp["W-"], 0.4, color="#762a83", label="W- (outside pattern)")
axs[1].set_yticks(y, Wp.index, fontsize=8); axs[1].axvline(0, color="black", lw=0.6)
axs[1].set_xlabel("weight (natural log of a likelihood ratio)"); axs[1].legend(fontsize=8, loc="lower right")
axs[1].set_title("Weights of the chosen binary patterns")
show(axs[2], post, "magma", f"WofE posterior (CI ratio {ci:.2f})", "probability per 2 km cell")
basemap(axs[2], roads=False)
axs[2].scatter(D["sites"].geometry.x / 1e3, D["sites"].geometry.y / 1e3, s=3, c="#4dd0e1", zorder=5)
fig.tight_layout(); fig.savefig(FIG / "tutorial_03_wofe.png", dpi=120); plt.close(fig)

# ---------------------------------------------------------------------------------------
# Step 3/4. Gradient boosting, and why random cross-validation lies
# ---------------------------------------------------------------------------------------
FEATS = [k for k in ev]
X = np.column_stack([ev[k][valid] for k in FEATS])
yv = dep[valid].astype(int)
xy = D["coords"][valid.ravel()]
gbm = HistGradientBoostingClassifier(max_iter=ITER, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
                                     l2_regularization=1.0, random_state=0)


def oof(model, Xm, splitter):
    p = np.full(len(yv), np.nan)
    for tr, te in splitter.split(Xm, yv):
        p[te] = model.fit(Xm[tr], yv[tr]).predict_proba(Xm[te])[:, 1]
    return p


def wofe_oof(splitter):
    """Weights of evidence re-fitted inside each fold (thresholds re-chosen on training cells)."""
    p = np.full(len(yv), np.nan)
    V = {k: ev[k][valid] for k in ev}
    for tr, te in splitter.split(X, yv):
        rules_f, _, _ = choose_patterns({k: v[tr] for k, v in V.items()}, yv[tr].astype(bool))
        evd = apply_rules(V, rules_f)          # training-fold thresholds applied to all cells
        Wf = weights_of_evidence({k: b[tr] for k, b in evd.items()}, yv[tr].astype(bool))
        # prior and weights come from the training cells only; the test cells are just scored
        prior = yv[tr].mean()
        logit = np.log(prior / (1 - prior)) + sum(np.where(b[te], Wf.loc[k, "W+"], Wf.loc[k, "W-"])
                                                  for k, b in evd.items())
        p[te] = 1 / (1 + np.exp(-logit))
    return p


rnd = StratifiedKFold(5, shuffle=True, random_state=0)
spa = SpatialBlockKFold(xy / 1000, BLOCK_KM, 5, buffer=BUFFER_KM, random_state=0)
Xc = xy / 1000
rows = []
for label, model_or_wofe, Xm in [("weights of evidence", "wofe", None),
                                 ("gradient boosting, geology", gbm, X),
                                 ("gradient boosting, geology + x/y", gbm, np.column_stack([X, Xc])),
                                 ("gradient boosting, x/y only", gbm, Xc)]:
    r = {}
    for cvname, cv in [("random", rnd), ("spatial", spa)]:
        p = wofe_oof(cv) if model_or_wofe == "wofe" else oof(model_or_wofe, Xm, cv)
        ok = np.isfinite(p)
        r[cvname] = roc_auc_score(yv[ok], p[ok])
        if cvname == "spatial" and label == "gradient boosting, geology":
            p_gbm_spatial = p
        if cvname == "spatial" and label == "weights of evidence":
            p_wofe_spatial = p
    rows.append({"model": label, "random_cv_auc": r["random"], "spatial_cv_auc": r["spatial"],
                 "optimism": r["random"] - r["spatial"]})
cvtab = pd.DataFrame(rows)
print("\nStep 4: random vs spatial-block CV (block %d km, buffer %d km)" % (BLOCK_KM, BUFFER_KM))
print(cvtab.round(3).to_string(index=False))
results["cv"] = cvtab.round(3).to_dict("records")

# how big should the blocks be? AUC of the geology-only model against block size
sizes = [2, 6, 10, 20, 30, 40] if not args.quick else [6, 20]
bs_auc = []
for b in sizes:
    p = oof(gbm, X, SpatialBlockKFold(xy / 1000, b, 5, buffer=0, random_state=1))
    bs_auc.append(roc_auc_score(yv, p))
results["block_size_auc"] = dict(zip(map(str, sizes), np.round(bs_auc, 3)))
print("block size (km) -> spatial-CV AUC:", results["block_size_auc"])

# Figure 4: what random CV and block CV look like, and what they report
fig, axs = plt.subplots(1, 4, figsize=(21, 5.6), gridspec_kw={"width_ratios": [1, 1, 1.25, 0.8]})
zoom = (EXT[0] + 60, EXT[0] + 140, EXT[3] - 110, EXT[3] - 30)
for a, cv, t in [(axs[0], rnd, "Random 5-fold: test cells (red) sit next to training cells"),
                 (axs[1], spa, f"Spatial blocks ({BLOCK_KM} km, {BUFFER_KM} km buffer, grey = dropped)")]:
    tr, te = next(iter(cv.split(X, yv)))
    lab = np.full(len(yv), 2.0); lab[tr] = 0; lab[te] = 1
    g = np.full(shape, np.nan); g[valid] = lab
    a.imshow(g, extent=EXT, cmap=ListedColormap(["#cfe8f3", "#e34a33", "0.6"]), vmin=0, vmax=2,
             interpolation="nearest")
    a.scatter(D["sites"].geometry.x / 1e3, D["sites"].geometry.y / 1e3, s=8, c="black", zorder=5)
    a.set_xlim(zoom[0], zoom[1]); a.set_ylim(zoom[2], zoom[3]); a.set_aspect("equal")
    a.set_title(t); a.set_xlabel("easting (km)"); a.set_ylabel("northing (km)")
axs[0].legend(handles=[Patch(fc="#cfe8f3", label="training"), Patch(fc="#e34a33", label="test"),
                       Patch(fc="0.6", label="buffer (unused)"),
                       plt.Line2D([], [], marker="o", ls="", color="black", ms=3, label="training sites")],
              loc="upper left", bbox_to_anchor=(0, -0.12), ncol=4, fontsize=8)
yy = np.arange(len(cvtab))
axs[2].barh(yy + 0.2, cvtab["random_cv_auc"], 0.4, color="0.7", label="random CV")
axs[2].barh(yy - 0.2, cvtab["spatial_cv_auc"], 0.4, color="#2b8cbe", label="spatial-block CV")
for i, r in cvtab.iterrows():
    axs[2].text(r["random_cv_auc"] + 0.005, i + 0.2, f"{r['random_cv_auc']:.3f}", va="center", fontsize=8)
    axs[2].text(r["spatial_cv_auc"] + 0.005, i - 0.2, f"{r['spatial_cv_auc']:.3f}", va="center", fontsize=8)
axs[2].set_yticks(yy, cvtab["model"]); axs[2].set_xlim(0.5, 1.0); axs[2].invert_yaxis()
axs[2].set_xlabel("ROC AUC on held-out cells"); axs[2].legend(loc="upper right", fontsize=8)
axs[2].set_title("Same models, two ways of testing")
axs[3].plot(sizes, bs_auc, "o-", color="#2b8cbe", ms=4)
axs[3].axvline(BLOCK_KM, color="0.5", ls=":", lw=0.8)
axs[3].set_xlabel("block size (km)"); axs[3].set_ylabel("spatial-CV ROC AUC (geology GBM)")
axs[3].set_title("How big should the blocks be?")
fig.tight_layout(); fig.savefig(FIG / "tutorial_04_cross_validation.png", dpi=120); plt.close(fig)

# ---------------------------------------------------------------------------------------
# Step 5. Success-rate vs prediction-rate curves
# ---------------------------------------------------------------------------------------
gbm_all = HistGradientBoostingClassifier(**gbm.get_params()).fit(X, yv)
p_in = gbm_all.predict_proba(X)[:, 1]
curves = [("GBM, fitted and scored on the same cells (success rate)", p_in, "0.6", "--"),
          ("WofE, same cells (success rate)", post[valid], "#c994c7", "--"),
          ("GBM, out-of-block (prediction rate)", p_gbm_spatial, "#2b8cbe", "-"),
          ("WofE, out-of-block (prediction rate)", p_wofe_spatial, "#dd1c77", "-"),
          ("single layer: distance to carbonate", -ev["dist_carbonate_km"][valid], "#41ab5d", ":")]
fig, ax = plt.subplots(figsize=(7.5, 6))
for lab, s, c, ls in curves:
    a_, cap, auc = success_rate_curve(s, yv.astype(bool))
    ax.plot(a_ * 100, cap * 100, color=c, ls=ls, lw=1.8, label=f"{lab}: area under curve {auc:.2f}")
ax.plot([0, 100], [0, 100], color="black", lw=0.6, ls=":", label="random ranking")
ct = capture_table(p_gbm_spatial, yv.astype(bool), cell_area_km2=cell_km2)
r10 = ct[ct.area_fraction == 0.1].iloc[0]
ax.axvline(10, color="0.5", lw=0.6)
ax.annotate(f"top 10% of area ({r10.area_km2:,.0f} km2)\nholds {r10.share_captured:.0%} of training cells\n"
            "(out-of-block GBM)", xy=(10, r10.share_captured * 100), xytext=(22, 30),
            arrowprops=dict(arrowstyle="->"), fontsize=8)
ax.set_xlabel("share of study area, ranked from most to least prospective (%)")
ax.set_ylabel("share of training cells captured (%)"); ax.set_xlim(0, 100); ax.set_ylim(0, 100)
ax.legend(fontsize=7, loc="lower right"); ax.set_title("Step 5. Success-rate and prediction-rate curves")
fig.tight_layout(); fig.savefig(FIG / "tutorial_05_success_rate.png", dpi=130); plt.close(fig)
print("\nStep 5: capture table, out-of-block GBM")
print(ct.round(3).to_string(index=False))
results["capture_gbm_oob"] = ct.round(3).to_dict("records")
results["capture_wofe_oob"] = capture_table(p_wofe_spatial, yv.astype(bool), cell_area_km2=cell_km2).round(3).to_dict("records")

# ---------------------------------------------------------------------------------------
# Step 7 (computed first, used for the ranking). Uncertainty from repeated block layouts
# ---------------------------------------------------------------------------------------
ens = spatial_cv_ensemble(gbm, X, yv, xy / 1000, BLOCK_KM, n_repeats=N_REPEATS, buffer=BUFFER_KM, random_state=7)
freq = top_frequency(ens["predictions"], 0.10)
grid = lambda v: (lambda g: (g.__setitem__(valid, v), g)[1])(np.full(shape, np.nan))  # noqa: E731
P_mean, P_sd, P_freq = grid(ens["mean"]), grid(ens["sd"]), grid(freq)
results["ensemble"] = {"repeats": N_REPEATS, "auc_mean": float(ens["auc"].mean()), "auc_sd": float(ens["auc"].std()),
                       "auc_min": float(ens["auc"].min()), "auc_max": float(ens["auc"].max()),
                       "cells_always_top10": int((freq == 1).sum()), "cells_sometimes_top10": int(((freq > 0) & (freq < 1)).sum())}
print(f"\nStep 7: {N_REPEATS} block layouts, out-of-block AUC {ens['auc'].mean():.3f} +/- {ens['auc'].std():.3f}")

# ---------------------------------------------------------------------------------------
# Step 6. From probability to a ranked list of 10 x 10 km blocks
# ---------------------------------------------------------------------------------------
blocks = aggregate_blocks(P_mean, 5, deposits=dep, sd=P_sd, transform=T,
                          extra={"top10_frequency": P_freq, "cover_share": np.where(valid, ev["young_basin_fill"], np.nan)})
from prospectivity.datasets import points_to_grid  # noqa: E402

rec = points_to_grid(D["all_sites"].geometry.x, D["all_sites"].geometry.y, T, shape)
blocks["mrds_gold_records"] = [int(rec[r * 5:(r + 1) * 5, c * 5:(c + 1) * 5].sum())
                               for r, c in zip(blocks.block_row, blocks.block_col)]
blocks["status"] = np.where(blocks["known_deposit_cells"] > 0, "known producer inside", "no recorded producer")
cx, cy = (blocks.xmin + blocks.xmax) / 2, (blocks.ymin + blocks.ymax) / 2
blocks["lon"], blocks["lat"] = gpd.points_from_xy(cx, cy, crs=CRS).to_crs(4326).x.round(3), \
    gpd.points_from_xy(cx, cy, crs=CRS).to_crs(4326).y.round(3)
top = blocks.head(15)
print("\nStep 6: top 15 of", len(blocks), "blocks (10 x 10 km)")
print(top[["rank", "mean_prob", "mean_sd", "top10_frequency", "known_deposit_cells", "mrds_gold_records",
           "cover_share", "lon", "lat"]]
      .round(3).to_string(index=False))
green = blocks[blocks.status == "no recorded producer"].head(5)
results["blocks"] = {"n": len(blocks), "top15": top[["rank", "mean_prob", "mean_sd", "top10_frequency",
                                                       "known_deposit_cells", "mrds_gold_records", "cover_share", "lon", "lat"]].round(3).to_dict("records"),
                     "top_greenfield": green[["rank", "mean_prob", "mean_sd", "top10_frequency", "mrds_gold_records", "cover_share",
                                              "lon", "lat"]].round(3).to_dict("records")}

fig, axs = plt.subplots(1, 2, figsize=(16, 7.6))
show(axs[0], P_mean, "magma", f"Step 3. Gradient boosting, out-of-block probability (mean of {N_REPEATS} layouts)",
     "probability per 2 km cell")
basemap(axs[0])
axs[0].scatter(D["sites"].geometry.x / 1e3, D["sites"].geometry.y / 1e3, s=4, c="#4dd0e1", zorder=5,
               label="training sites")
axs[0].legend(loc="lower right", fontsize=8)
bg = km(blocks_geodataframe(blocks, CRS))
bg.plot(ax=axs[1], column="mean_prob", cmap="magma", edgecolor="0.6", lw=0.3,
        legend=True, legend_kwds={"label": "mean probability in block", "shrink": 0.8})
t15 = bg.head(15)
t15[t15.status == "known producer inside"].boundary.plot(ax=axs[1], color="#4dd0e1", lw=2)
t15[t15.status != "known producer inside"].boundary.plot(ax=axs[1], color="#7fff00", lw=2.4)
for g, r in zip(t15.geometry, t15["rank"]):
    axs[1].text(g.centroid.x, g.centroid.y, str(r), ha="center", va="center", fontsize=8, color="white",
                fontweight="bold", zorder=9, path_effects=[pe.withStroke(linewidth=2, foreground="black")])
basemap(axs[1], roads=False)
axs[1].legend(handles=[Patch(fc="none", ec="#4dd0e1", lw=2, label="top 15, known producer inside"),
                       Patch(fc="none", ec="#7fff00", lw=2, label="top 15, no recorded producer")],
              loc="lower right", fontsize=8)
axs[1].set_title("Step 6. Ranked 10 x 10 km blocks (numbers = rank)")
fig.tight_layout(rect=(0, 0, 1, 0.98)); fig.savefig(FIG / "tutorial_06_ranking.png", dpi=120); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(16, 7.4))
show(axs[0], P_sd, "cividis", f"Spread (SD) of out-of-block probability over {N_REPEATS} block layouts",
     "standard deviation")
basemap(axs[0], roads=False)
show(axs[1], P_freq, "viridis", "How often each cell ranks in the top 10% of the area", "share of layouts",
     vmin=0, vmax=1)
basemap(axs[1], roads=False)
for a in axs:
    a.scatter(D["sites"].geometry.x / 1e3, D["sites"].geometry.y / 1e3, s=3, c="#ff6f61", zorder=5)
fig.suptitle("Step 7. Uncertainty: red dots are training sites", y=0.99)
fig.tight_layout(); fig.savefig(FIG / "tutorial_07_uncertainty.png", dpi=120); plt.close(fig)

# ---------------------------------------------------------------------------------------
# Step 8. Honest limits: label bias. Where have people looked?
# ---------------------------------------------------------------------------------------
from scipy import ndimage  # noqa: E402

any_rec = points_to_grid(D["all_sites"].geometry.x, D["all_sites"].geometry.y, T, shape) > 0
explored = ndimage.distance_transform_edt(~any_rec) * (T.a / 1000) <= 6
cover = ev["young_basin_fill"] > 0.5
cats = {"exposed bedrock, near a recorded site": valid & ~cover & explored,
        "exposed bedrock, no record within 6 km": valid & ~cover & ~explored,
        "basin fill, near a recorded site": valid & cover & explored,
        "basin fill, no record within 6 km": valid & cover & ~explored}
bias = pd.DataFrame([{"zone": k, "area_share": m.sum() / valid.sum(), "training_cell_share": (dep & m).sum() / dep.sum(),
                      "mean_probability": float(np.nanmean(P_mean[m]))} for k, m in cats.items()])
print("\nStep 8: where the training sites and the predictions sit")
print(bias.round(3).to_string(index=False))
results["bias"] = bias.round(3).to_dict("records")
# Coolbaugh et al. (2007): recompute the weights using only the explored ground. If a
# pattern's contrast shrinks there, part of its apparent strength was "where people looked".
W_exp = weights_of_evidence({k: v[valid & explored] for k, v in evidence.items()}, dep[valid & explored])
cmp_ = pd.DataFrame({"C_all_area": W["C"], "C_explored_only": W_exp["C"]})
print("\nContrast C over the whole area vs explored ground only (Coolbaugh et al., 2007 style)")
print(cmp_.round(2).to_string())
results["bias_contrast"] = cmp_.round(3).reset_index().to_dict("records")
fig, axs = plt.subplots(1, 2, figsize=(16, 6.6), gridspec_kw={"width_ratios": [1, 1.1]})
zone = np.full(shape, np.nan)
for i, m in enumerate(cats.values()):
    zone[m] = i
ZC = ["#8c510a", "#dfc27d", "#35978f", "#c7eae5"]
axs[0].imshow(zone, extent=EXT, cmap=ListedColormap(ZC), vmin=0, vmax=3, interpolation="nearest")
basemap(axs[0], roads=False)
axs[0].legend(handles=[Patch(fc=c, label=f"{k} ({bias.area_share[i]:.0%} of area)")
                       for i, (c, k) in enumerate(zip(ZC, cats))], loc="lower right", fontsize=7)
axs[0].set_title("Exposure and exploration footprint (any MRDS gold record within 6 km)")
yy = np.arange(len(cmp_)); w = 0.38
axs[1].barh(yy - w / 2, cmp_["C_all_area"], w, color="0.6", label="whole study area")
axs[1].barh(yy + w / 2, cmp_["C_explored_only"], w, color="#35978f", label="explored ground only")
for i, (c1, c2) in enumerate(zip(cmp_["C_all_area"], cmp_["C_explored_only"])):
    axs[1].text(max(c1, 0) + 0.03, i - w / 2, f"{c1:.2f}", va="center", fontsize=8)
    axs[1].text(max(c2, 0) + 0.03, i + w / 2, f"{c2:.2f}", va="center", fontsize=8)
axs[1].set_yticks(yy, cmp_.index); axs[1].invert_yaxis(); axs[1].axvline(0, color="black", lw=0.6)
axs[1].set_xlabel("contrast C = W+ - W-  (larger = stronger association)")
axs[1].legend(loc="lower right", fontsize=8)
axs[1].set_title("Step 8. Weights re-estimated on explored ground only")
fig.tight_layout(); fig.savefig(FIG / "tutorial_08_label_bias.png", dpi=120); plt.close(fig)

# ---------------------------------------------------------------------------------------
# GIS outputs: GeoTIFF + GeoPackage for ArcGIS Pro / QGIS
# ---------------------------------------------------------------------------------------
tags = {"source": "subsurface-prospectivity examples/tutorial_nevada_gold.py",
        "data": "USGS MRDS, USGS SGMC, NOAA GRAV2022 beta, NOAA EMAG2v3 (see data/nevada_gold/README.md)",
        "units": "probability that a 2 km cell holds at least one MRDS gold producer"}
write_geotiff(OUT / "prospectivity.tif",
              np.stack([P_mean, P_sd, P_freq, post, grid(p_wofe_spatial)]).astype("float32"), T, CRS, nodata=np.nan,
              band_names=["gbm_oob_mean", "gbm_oob_sd", "gbm_top10_frequency", "wofe_posterior_insample",
                          "wofe_oob"], tags=tags)
write_vector(blocks_geodataframe(blocks, CRS), OUT / "targets.gpkg", "ranked_blocks_10km")
q90 = np.nanquantile(P_mean[valid], 0.95)
targets = polygons_from_labels(np.where(valid & (P_mean >= q90), 1, 0), T, CRS, {1: "top 5% of area"}, min_pixels=2)
targets["area_km2"] = targets.area_m2 / 1e6
write_vector(targets, OUT / "targets.gpkg", "top5pct_target_areas")
write_vector(D["sites"][["DEP_ID", "SITE_NAME", "DEV_STAT", "CODE_LIST", "URL", "geometry"]], OUT / "targets.gpkg",
             "training_sites")
(OUT / "tutorial_results.json").write_text(json.dumps(results, indent=1, default=float))
print("\nwrote", sorted(p.name for p in OUT.iterdir() if p.suffix in {".tif", ".gpkg", ".json"}))
print("figures in", FIG)
