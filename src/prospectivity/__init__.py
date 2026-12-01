"""prospectivity — spatially honest ML prospectivity mapping."""
from .wofe import weights_of_evidence, wofe_posterior
from .spatial_cv import SpatialBlockKFold, compare_cv
from .curves import success_rate_curve
from .synthetic import make_basin

__all__ = ["weights_of_evidence", "wofe_posterior", "SpatialBlockKFold", "compare_cv",
           "success_rate_curve", "make_basin"]
__version__ = "0.1.0"
