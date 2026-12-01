"""Demo: WofE baseline vs gradient boosting; random vs spatial-block CV; success-rate curves.

    python examples/demo.py [--quick]
"""
import argparse
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

from prospectivity import (compare_cv, make_basin, success_rate_curve, weights_of_evidence,
                           wofe_posterior)

ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
out = pathlib.Path("outputs"); out.mkdir(exist_ok=True)

B = make_basin(90 if args.quick else 160, seed=2)
cov, D = B["covariates"], B["deposits"]
print(f"{D.sum()} discoveries over {D.size} cells ({D.mean():.2%})")

# 1) Weights of Evidence on binarised evidence
evidence = {"deep_basin": cov["basin_depth"] > 0.5, "gravity_low": cov["gravity"] < -0.5,
            "near_fault": cov["dist_fault_km"] < 3, "hot": cov["heat_flow"] > 0.5}
W = weights_of_evidence(evidence, D)
print(W.round(2).to_string())
post = wofe_posterior(evidence, W, D)

# 2) ML with and without the classic mistake (raw coordinates as features)
names = list(cov)
X = np.column_stack([cov[k].ravel() for k in names])
Xc = np.column_stack([X, B["coords"]])
y = D.ravel().astype(int)
rf = RandomForestClassifier(300, min_samples_leaf=3, n_jobs=-1, random_state=0)
gb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0)
for label, model, feats in [("GBM, geology only", gb, X), ("RF + x/y coordinates", rf, Xc)]:
    r = compare_cv(model, feats, y, B["coords"], block_size=20, buffer=3)
    print(f"{label:24s} random-CV AUC {r['random_auc']:.3f}  |  spatial-CV AUC {r['spatial_auc']:.3f}"
          f"  |  optimism {r['optimism']:+.3f}")

gb.fit(X, y)
ml = gb.predict_proba(X)[:, 1].reshape(D.shape)
fig, ax = plt.subplots(1, 4, figsize=(18, 4.5))
for a, (im, t) in zip(ax[:3], [(B["p_true"], "Hidden true probability"),
                               (post, "Weights-of-Evidence posterior"),
                               (ml, "Gradient-boosting prospectivity")]):
    a.imshow(im, cmap="magma"); a.set_title(t); a.axis("off")
ax[0].contour(D, levels=[0.5], colors="cyan", linewidths=.5)
for s, lab in [(B["p_true"], "oracle"), (post, "WofE"), (ml, "GBM (in-sample)"),
               (cov["noise_smooth_1"], "noise layer")]:
    area, cap, auc = success_rate_curve(s, D)
    ax[3].plot(area, cap, label=f"{lab} (AUC {auc:.2f})")
ax[3].plot([0, 1], [0, 1], "k:", lw=.8); ax[3].set_xlabel("fraction of area (ranked)")
ax[3].set_ylabel("fraction of discoveries"); ax[3].legend(fontsize=8); ax[3].set_title("Success-rate curves")
fig.tight_layout(); fig.savefig(out / "prospectivity.png", dpi=120)
print("saved", out / "prospectivity.png")
