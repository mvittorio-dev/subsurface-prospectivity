"""Weights of Evidence (Bonham-Carter, 1994) — the classic knowledge/data-driven baseline."""
import numpy as np
import pandas as pd


def weights_of_evidence(evidence: dict, deposits, unit_area=1.0):
    """Compute W+, W−, contrast C and studentised C for binary evidence layers.

    evidence: {name: boolean array}; deposits: boolean array (same shape).
    """
    D = np.asarray(deposits, bool).ravel()
    rows = []
    for name, B in evidence.items():
        B = np.asarray(B, bool).ravel()
        n_bd = (B & D).sum() + 0.5; n_b = B.sum() + 1
        n_nbd = (~B & D).sum() + 0.5; n_nb = (~B).sum() + 1
        nd = D.sum() + 1; nnd = (~D).sum() + 1
        p_b_d, p_b_nd = n_bd / nd, (n_b - n_bd) / nnd
        p_nb_d, p_nb_nd = n_nbd / nd, (n_nb - n_nbd) / nnd
        wp, wm = np.log(p_b_d / p_b_nd), np.log(p_nb_d / p_nb_nd)
        s_wp = np.sqrt(1 / n_bd + 1 / max(n_b - n_bd, 1))
        s_wm = np.sqrt(1 / n_nbd + 1 / max(n_nb - n_nbd, 1))
        C = wp - wm
        rows.append({"layer": name, "W+": wp, "W-": wm, "C": C, "studentized_C": C / np.hypot(s_wp, s_wm),
                     "deposits_in_pattern": int(n_bd - 0.5), "area_fraction": B.mean()})
    return pd.DataFrame(rows).set_index("layer")


def wofe_posterior(evidence: dict, weights: pd.DataFrame, deposits):
    """Posterior probability map assuming conditional independence (check it!)."""
    D = np.asarray(deposits, bool)
    prior = D.mean()
    logit = np.full(D.shape, np.log(prior / (1 - prior)))
    for name, B in evidence.items():
        logit += np.where(B, weights.loc[name, "W+"], weights.loc[name, "W-"])
    return 1 / (1 + np.exp(-logit))
