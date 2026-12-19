"""Logistic regression on frozen representations, with stimulus-grouped folds shared by every
model, layer, window and modality, so that EEG and MEG of a trial and the presentations of an
image always fall in the same partition."""

import numpy as np
import pandas as pd
from omegaconf import DictConfig
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_folds(y: np.ndarray, groups: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Outer fold of each trial: stratified by label, grouped by stimulus image."""
    folds = np.empty(len(y), dtype=int)
    splitter = StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed)
    for fold, (_, test) in enumerate(splitter.split(y, y, groups)):
        folds[test] = fold
    return folds


def fit(X: np.ndarray, y: np.ndarray, groups: np.ndarray, cfg: DictConfig, seed: int):
    """Standardization, optional PCA (``cfg.pca`` components) and logistic regression, its L2
    strength chosen by grouped inner folds; every step is fitted on the training data."""
    inner = list(
        StratifiedGroupKFold(cfg.inner_folds, shuffle=True, random_state=seed).split(X, y, groups)
    )
    classifier = LogisticRegressionCV(
        alphas=list(cfg.alphas), cv=inner, scoring="balanced_accuracy", max_iter=cfg.max_iter
    )
    reduce = [PCA(cfg.pca, random_state=seed)] if cfg.get("pca") else []
    return make_pipeline(StandardScaler(), *reduce, classifier).fit(X, y)


def decode(
    features: dict[str, np.ndarray],
    y: np.ndarray,
    groups: np.ndarray,
    folds: np.ndarray,
    cfg: DictConfig,
    seed: int,
    cross: bool = True,
) -> pd.DataFrame:
    """Out-of-fold predictions of a decoder trained on each feature set and tested on each
    (cross=True) or on its own. Cross-modal tests apply the trained decoder unchanged ("raw"),
    or after standardizing the test modality with its own training-fold statistics, which
    uses no labels ("aligned")."""
    rows = []
    for fold in np.unique(folds):
        train, test = folds != fold, folds == fold
        for source, X in features.items():
            model = fit(X[train], y[train], groups[train], cfg, seed)
            targets = features if cross else {source: X}
            for target, Z in targets.items():
                variants = {"raw": model.predict(Z[test])}
                if target != source:
                    aligned = StandardScaler().fit(Z[train]).transform(Z[test])
                    variants["aligned"] = model[1:].predict(aligned)
                for variant, predicted in variants.items():
                    rows.append(
                        pd.DataFrame(
                            {
                                "trial": np.flatnonzero(test),
                                "fold": fold,
                                "train": source,
                                "test": target,
                                "variant": variant,
                                "y_true": y[test],
                                "y_pred": predicted,
                                "alpha": model[-1].alpha_,
                            }
                        )
                    )
    return pd.concat(rows, ignore_index=True)


def score(predictions: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Balanced accuracy and macro F1 of pooled out-of-fold predictions per group."""

    def metrics(group: pd.DataFrame) -> pd.Series:
        return pd.Series(
            {
                "balanced_accuracy": balanced_accuracy_score(group.y_true, group.y_pred),
                "macro_f1": f1_score(group.y_true, group.y_pred, average="macro"),
                "n_trials": len(group),
            }
        )

    return predictions.groupby(by, observed=True, dropna=False).apply(metrics).reset_index()
