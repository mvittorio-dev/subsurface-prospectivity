"""How sure is the map? Out-of-block predictions repeated over many block layouts.

A single spatial-CV run gives one out-of-block prediction per cell. Repeating it with
different random block-to-fold assignments and shifted block grids gives a small
ensemble: its spread shows where the prediction depends on which neighbouring ground
happened to be in training. ``top_frequency`` turns that into the question a manager
asks: "how often does this cell make the top 10%?".
"""
from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

from .spatial_cv import SpatialBlockKFold


def spatial_cv_ensemble(model, X, y, coords, block_size, n_repeats=10, n_splits=5, buffer=0.0,
                        random_state=0):
    """Out-of-block predictions for every sample, repeated ``n_repeats`` times.

    Each repeat shifts the block grid by a random offset and reassigns blocks to folds.
    Returns dict with ``predictions`` (n_repeats, n_samples; NaN where a sample was never
    in a test fold), ``mean``, ``sd`` and the per-repeat out-of-block ``auc``.
    """
    X = np.asarray(X); y = np.asarray(y)
    coords = np.asarray(coords, float)
    rng = np.random.default_rng(random_state)
    preds = np.full((n_repeats, len(y)), np.nan)
    aucs = []
    for r in range(n_repeats):
        shift = rng.uniform(0, block_size, 2)
        cv = SpatialBlockKFold(coords + shift, block_size, n_splits, buffer, int(rng.integers(1 << 30)))
        for tr, te in cv.split(X):
            m = clone(model).fit(X[tr], y[tr])
            preds[r, te] = m.predict_proba(X[te])[:, 1]
        ok = np.isfinite(preds[r])
        aucs.append(roc_auc_score(y[ok], preds[r, ok]))
    with np.errstate(all="ignore"):
        return {"predictions": preds, "mean": np.nanmean(preds, 0), "sd": np.nanstd(preds, 0),
                "auc": np.array(aucs)}


def top_frequency(predictions, top=0.1):
    """Fraction of ensemble members in which each sample ranks in the top ``top`` share."""
    P = np.asarray(predictions, float)
    out = np.zeros(P.shape[1])
    n = np.zeros(P.shape[1])
    for row in P:
        ok = np.isfinite(row)
        cut = np.quantile(row[ok], 1 - top)
        out[ok] += row[ok] >= cut
        n[ok] += 1
    with np.errstate(invalid="ignore"):
        return out / n
