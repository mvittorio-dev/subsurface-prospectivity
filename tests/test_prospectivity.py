import numpy as np
from sklearn.ensemble import RandomForestClassifier
from prospectivity import (SpatialBlockKFold, compare_cv, make_basin, success_rate_curve,
                           weights_of_evidence, wofe_posterior)


def test_wofe_signs():
    B = make_basin(100, seed=1)
    ev = {"deep": B["covariates"]["basin_depth"] > 0.5,
          "noise": B["covariates"]["noise_smooth_1"] > 0.5}
    W = weights_of_evidence(ev, B["deposits"])
    assert W.loc["deep", "C"] > 1 and W.loc["deep", "studentized_C"] > 2
    post = wofe_posterior(ev, W, B["deposits"])
    assert post.shape == B["deposits"].shape and 0 < post.min() < post.max() < 1


def test_blocks_are_disjoint_and_buffered():
    xy = np.random.default_rng(0).uniform(0, 100, (2000, 2))
    folds = list(SpatialBlockKFold(xy, 20, 5, buffer=5).split())
    seen = np.zeros(len(xy), int)
    for tr, te in folds:
        assert np.intersect1d(tr, te).size == 0
        from scipy.spatial import cKDTree
        assert cKDTree(xy[te]).query(xy[tr])[0].min() >= 5
        seen[te] += 1
    assert np.all(seen == 1)


def test_random_cv_is_optimistic_with_coordinates():
    B = make_basin(80, seed=3)
    X = np.column_stack([B["covariates"][k].ravel() for k in B["covariates"]] + [B["coords"]])
    r = compare_cv(RandomForestClassifier(100, min_samples_leaf=3, random_state=0, n_jobs=-1),
                   X, B["deposits"].ravel().astype(int), B["coords"], block_size=20)
    assert r["optimism"] > 0


def test_success_rate():
    s = np.r_[np.ones(10), np.zeros(90)]; d = s.astype(bool)
    _, cap, auc = success_rate_curve(s, d)
    assert cap[9] == 1 and auc > 0.9
