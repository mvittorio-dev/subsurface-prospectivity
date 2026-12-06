"""prospectivity — spatially honest ML prospectivity mapping."""
from .wofe import best_threshold, ci_ratio, threshold_scan, weights_of_evidence, wofe_posterior
from .spatial_cv import SpatialBlockKFold, compare_cv
from .curves import success_rate_curve
from .synthetic import make_basin
from .ranking import aggregate_blocks, capture_table
from .uncertainty import spatial_cv_ensemble, top_frequency

__all__ = ["weights_of_evidence", "wofe_posterior", "threshold_scan", "best_threshold", "ci_ratio",
           "SpatialBlockKFold", "compare_cv", "success_rate_curve", "make_basin",
           "capture_table", "aggregate_blocks", "spatial_cv_ensemble", "top_frequency"]
__version__ = "0.1.0"
