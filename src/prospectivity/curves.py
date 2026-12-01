"""Success-rate / prediction-rate curves (Chung & Fabbri, 1999)."""
import numpy as np


def success_rate_curve(score, deposits):
    """Return (area_fraction, deposit_fraction, auc). Higher AUC = more deposits captured
    in less ranked area — the exploration-budget view of model skill."""
    s = np.asarray(score, float).ravel(); d = np.asarray(deposits, bool).ravel()
    ok = np.isfinite(s); s, d = s[ok], d[ok]
    order = np.argsort(-s)
    cum = np.cumsum(d[order]) / max(d.sum(), 1)
    area = np.arange(1, len(s) + 1) / len(s)
    return area, cum, float(np.trapezoid(cum, area))
