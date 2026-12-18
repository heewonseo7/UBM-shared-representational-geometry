"""Representational similarity between EEG and MEG: correlation-distance RDMs of items
(trials or stimulus presentations) compared by Spearman correlation."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def rdm(X: np.ndarray) -> np.ndarray:
    """1 - Pearson correlation between items after z-scoring each feature across items."""
    X = (X - X.mean(0)) / (X.std(0) + 1e-12)
    return 1.0 - np.corrcoef(X)


def rank_matrix(rdm_: np.ndarray) -> np.ndarray:
    """Symmetric matrix of the standardized ranks of the RDM's upper triangle: dot products
    of two such upper triangles are Spearman correlations, also after permuting items."""
    upper = np.triu_indices(len(rdm_), 1)
    r = rankdata(rdm_[upper])
    r = (r - r.mean()) / np.linalg.norm(r - r.mean())
    out = np.zeros_like(rdm_)
    out[upper] = r
    return out + out.T


def upper(matrix: np.ndarray) -> np.ndarray:
    return matrix[np.triu_indices(len(matrix), 1)]


def permutation_null(eeg_upper: np.ndarray, meg_ranks: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Spearman correlations with the MEG items shuffled (shuffled-trial control); the EEG
    RDM as its ranked upper triangle, the MEG RDM as its rank matrix."""
    rng = np.random.default_rng(seed)
    orders = (rng.permutation(len(meg_ranks)) for _ in range(n))
    return np.array([eeg_upper @ upper(meg_ranks[np.ix_(o, o)]) for o in orders])


def presentation_pairs(trials: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Row indices of the first and second presentation of each stimulus shown twice."""
    trials = trials.reset_index(drop=True)
    shown = trials[trials.groupby("stimulus").stimulus.transform("size") == 2]
    shown = shown.sort_values(["stimulus", "run", "onset"])
    order = shown.groupby("stimulus").cumcount().to_numpy()
    return shown.index[order == 0].to_numpy(), shown.index[order == 1].to_numpy()


def compare(
    eeg: np.ndarray, meg: np.ndarray, trials: pd.DataFrame, n_permutations: int, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """EEG/MEG similarity for every pair of layers (inputs: items, layers, dim) on the same
    trials ("same_trial": simultaneous recordings, which share trial-specific noise) and
    across presentations ("cross_presentation": EEG of one presentation of each image
    against MEG of the other, both directions averaged: stimulus-driven only), with a
    shuffled-trial null for matching layers."""
    first, second = presentation_pairs(trials)
    sets = {
        "same_trial": [(np.arange(len(eeg)), np.arange(len(meg)))],
        "cross_presentation": [(first, second), (second, first)],
    }
    matrices, nulls = [], []
    for control, pairs in sets.items():
        ranks = [
            (
                np.stack([upper(rank_matrix(rdm(eeg[e, i]))) for i in range(eeg.shape[1])]),
                [rank_matrix(rdm(meg[m, j])) for j in range(meg.shape[1])],
            )
            for e, m in pairs
        ]
        matrix = np.mean([a @ np.stack([upper(r) for r in b]).T for a, b in ranks], axis=0)
        i, j = np.indices(matrix.shape)
        matrices.append(
            pd.DataFrame(
                {
                    "control": control,
                    "eeg_layer": i.ravel(),
                    "meg_layer": j.ravel(),
                    "rho": matrix.ravel(),
                }
            )
        )
        for layer in range(min(matrix.shape)):
            null = np.mean(
                [permutation_null(a[layer], b[layer], n_permutations, seed) for a, b in ranks],
                axis=0,
            )
            observed = matrix[layer, layer]
            nulls.append(
                {
                    "control": control,
                    "layer": layer,
                    "rho": observed,
                    "null_mean": null.mean(),
                    "null_95": np.quantile(null, 0.95),
                    "p": (1 + (null >= observed).sum()) / (1 + len(null)),
                }
            )
    return pd.concat(matrices, ignore_index=True), pd.DataFrame(nulls)
