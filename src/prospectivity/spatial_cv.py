"""Spatial block cross-validation.

Random K-fold leaks information when neighbouring cells (spatially
autocorrelated) land in both train and test. It inflates skill and hides
overfitting (Roberts et al., 2017; Ploton et al., 2020). Blocks at least as
large as the autocorrelation range give an honest estimate of how a model will
perform in an *unexplored* area — the real question in exploration.
"""
import numpy as np
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold


class SpatialBlockKFold:
    """sklearn-compatible splitter: assigns square blocks of ``block_size`` (map
    units) to folds at random; optional ``buffer`` removes training cells within
    that distance of any test cell."""

    def __init__(self, coords, block_size, n_splits=5, buffer=0.0, random_state=0):
        self.coords = np.asarray(coords, float)
        self.block_size, self.n_splits, self.buffer = block_size, n_splits, buffer
        self.random_state = random_state

    def get_n_splits(self, *_, **__):
        return self.n_splits

    def split(self, X=None, y=None, groups=None):
        cells = np.floor(self.coords / self.block_size).astype(np.int64)
        # One id per (column, row) block. Using the pair itself avoids collisions that an
        # arithmetic key such as bx * K + by produces for negative or large coordinates.
        _, block = np.unique(cells, axis=0, return_inverse=True)
        block = block.ravel()
        rng = np.random.default_rng(self.random_state)
        folds = (rng.permutation(block.max() + 1) % self.n_splits)[block]
        for k in range(self.n_splits):
            test = folds == k
            train = ~test
            if self.buffer > 0:
                from scipy.spatial import cKDTree
                d, _ = cKDTree(self.coords[test]).query(self.coords[train], k=1)
                tr_idx = np.flatnonzero(train)
                train[tr_idx[d < self.buffer]] = False
            yield np.flatnonzero(train), np.flatnonzero(test)


def _cv_auc(model, X, y, splitter):
    scores = []
    for tr, te in splitter.split(X, y):
        if len(np.unique(y[te])) < 2:
            continue
        m = clone(model).fit(X[tr], y[tr])
        scores.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
    return np.array(scores)


def compare_cv(model, X, y, coords, block_size, n_splits=5, buffer=0.0, random_state=0):
    """Return dict with AUC mean/std under random vs spatial-block CV and the optimism gap."""
    rnd = _cv_auc(model, X, y, StratifiedKFold(n_splits, shuffle=True, random_state=random_state))
    spa = _cv_auc(model, X, y, SpatialBlockKFold(coords, block_size, n_splits, buffer, random_state))
    return {"random_auc": rnd.mean(), "random_sd": rnd.std(),
            "spatial_auc": spa.mean(), "spatial_sd": spa.std(),
            "optimism": rnd.mean() - spa.mean()}
