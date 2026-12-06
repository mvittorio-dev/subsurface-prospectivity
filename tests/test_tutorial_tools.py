import numpy as np
import pytest

from prospectivity import (aggregate_blocks, best_threshold, capture_table, ci_ratio, make_basin,
                           spatial_cv_ensemble, threshold_scan, top_frequency)
from prospectivity.datasets import points_to_grid


def test_threshold_scan_finds_the_real_cutoff():
    rng = np.random.default_rng(0)
    dist = rng.uniform(0, 20, 5000)
    dep = (dist < 4) & (rng.random(5000) < 0.2)
    scan = threshold_scan(dist, dep, np.arange(1, 15), below=True)
    assert 3 <= best_threshold(scan) <= 5
    assert scan["C"].iloc[0] > 0


def test_ci_ratio_is_one_for_calibrated_probabilities():
    p = np.full(1000, 0.05); d = np.zeros(1000, bool); d[:50] = True
    assert ci_ratio(p, d) == pytest.approx(1.0)
    assert ci_ratio(p * 2, d) == pytest.approx(0.5)


def test_capture_table_and_lift():
    s = np.r_[np.ones(10), np.zeros(90)]; d = s.astype(bool)
    t = capture_table(s, d, fractions=(0.1, 0.5))
    assert t.loc[0, "share_captured"] == 1 and t.loc[0, "lift"] == pytest.approx(10)
    assert t.loc[1, "deposits_captured"] == 10


def test_aggregate_blocks_ranks_and_bounds():
    from rasterio.transform import from_origin
    p = np.zeros((10, 10)); p[:5, 5:] = 0.9
    dep = np.zeros_like(p, bool); dep[0, 9] = True
    df = aggregate_blocks(p, 5, deposits=dep, transform=from_origin(0, 100, 10, 10))
    assert len(df) == 4 and df.loc[0, "rank"] == 1
    assert df.loc[0, "known_deposit_cells"] == 1
    assert (df.loc[0, "xmin"], df.loc[0, "ymax"]) == (50, 100)


def test_ensemble_and_top_frequency():
    from sklearn.linear_model import LogisticRegression
    B = make_basin(40, seed=1)
    X = np.column_stack([B["covariates"][k].ravel() for k in B["covariates"]])
    y = B["deposits"].ravel().astype(int)
    e = spatial_cv_ensemble(LogisticRegression(max_iter=500), X, y, B["coords"], 10, n_repeats=3)
    assert e["predictions"].shape == (3, len(y)) and np.isfinite(e["mean"]).all()
    assert 0.5 < e["auc"].mean() <= 1
    f = top_frequency(e["predictions"], 0.1)
    assert f.min() >= 0 and f.max() <= 1 and abs(np.mean(f) - 0.1) < 0.02


def test_points_to_grid():
    from rasterio.transform import from_origin
    g = points_to_grid([5, 5, 15, 500], [95, 95, 85, 0], from_origin(0, 100, 10, 10), (10, 10))
    assert g[0, 0] == 2 and g[1, 1] == 1 and g.sum() == 3


def test_nevada_sample_loads():
    pytest.importorskip("geopandas")
    from prospectivity.datasets import load_nevada_gold
    D = load_nevada_gold()
    assert D["crs"].to_epsg() == 32611 and D["shape"] == (126, 103)
    assert "dist_carbonate_km" in D["evidence"] and D["deposits"].sum() > 100
    assert len(D["all_sites"]) >= len(D["sites"])
