import numpy as np

from prospectivity.spatial_cv import SpatialBlockKFold


def _block_folds(coords, block_size, n_splits=5):
    folds = np.empty(len(coords), int)
    for k, (_, te) in enumerate(SpatialBlockKFold(coords, block_size, n_splits=n_splits).split()):
        folds[te] = k
    return folds


def test_distinct_blocks_are_never_merged():
    # With the old key bx * 100003 + by, blocks (0, 0) and (-1, 100003) shared one id.
    coords = np.array([[0.5, 0.5], [-0.5, 100003.5]])
    cv = SpatialBlockKFold(coords, 1.0, n_splits=2, random_state=0)
    tests = [te.tolist() for _, te in cv.split()]
    assert sorted(tests) == [[0], [1]]


def test_cells_in_one_block_stay_together():
    rng = np.random.default_rng(0)
    coords = rng.uniform(-50_000, 50_000, size=(2_000, 2))      # negative projected coordinates
    folds = _block_folds(coords, 10_000)
    block = [tuple(b) for b in np.floor(coords / 10_000).astype(int)]
    by_block = {}
    for b, f in zip(block, folds):
        by_block.setdefault(b, set()).add(f)
    assert all(len(f) == 1 for f in by_block.values())
    assert len(set(folds)) == 5
