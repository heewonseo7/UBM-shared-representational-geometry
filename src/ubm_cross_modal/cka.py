"""Centered kernel alignment between EEG and MEG: debiased linear CKA of items (trials or
stimulus presentations)."""

import numpy as np
import pandas as pd

from ubm_cross_modal.rsa import presentation_pairs


def kernel(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Linear kernel of the centered items with a zero diagonal, its row sums and total."""
    X = X - X.mean(0)
    K = X @ X.T
    np.fill_diagonal(K, 0.0)
    rows = K.sum(1)
    return K, rows, rows.sum()


def hsic(a: tuple, b: tuple) -> float:
    """Unbiased HSIC estimate from two kernels."""
    K, rk, sk = a
    L, rl, sl = b
    n = len(K)
    return (np.sum(K * L) + sk * sl / ((n - 1) * (n - 2)) - 2 * rk @ rl / (n - 2)) / (n * (n - 3))


def cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Debiased linear CKA between paired items (items, dim)."""
    a, b = kernel(X), kernel(Y)
    return hsic(a, b) / np.sqrt(hsic(a, a) * hsic(b, b))


def compare(eeg: np.ndarray, meg: np.ndarray, trials: pd.DataFrame) -> pd.DataFrame:
    """EEG/MEG CKA for every pair of layers (inputs: items, layers, dim) on the same trials
    ("same_trial": simultaneous recordings, which share trial-specific noise), across
    presentations ("cross_presentation": EEG of one presentation of each image against MEG of
    the other, both directions averaged: stimulus-driven only), and across presentations
    within each category ("within_category": averaged over categories: beyond category)."""
    first, second = presentation_pairs(trials)
    category = trials.category.to_numpy()[first]
    sets = {
        "same_trial": [(np.arange(len(eeg)), np.arange(len(meg)))],
        "cross_presentation": [(first, second), (second, first)],
        "within_category": [
            (e[category == c], m[category == c])
            for c in np.unique(category)
            for e, m in [(first, second), (second, first)]
        ],
    }
    matrices = []
    for control, pairs in sets.items():
        values = []
        for e, m in pairs:
            a = [kernel(eeg[e, i]) for i in range(eeg.shape[1])]
            b = [kernel(meg[m, j]) for j in range(meg.shape[1])]
            norm = np.sqrt(np.outer([hsic(k, k) for k in a], [hsic(k, k) for k in b]))
            values.append(np.array([[hsic(x, y) for y in b] for x in a]) / norm)
        matrix = np.mean(values, axis=0)
        i, j = np.indices(matrix.shape)
        matrices.append(
            pd.DataFrame(
                {
                    "control": control,
                    "eeg_layer": i.ravel(),
                    "meg_layer": j.ravel(),
                    "cka": matrix.ravel(),
                }
            )
        )
    return pd.concat(matrices, ignore_index=True)
