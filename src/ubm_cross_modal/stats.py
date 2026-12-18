"""Subject-level summaries and tests: subjects are the unit of inference."""

import numpy as np
import pandas as pd
from scipy import stats


def summarize(df: pd.DataFrame, value: str, by: list[str]) -> pd.DataFrame:
    """Mean over subjects with a t-based 95% confidence interval."""

    def ci(x: pd.Series) -> pd.Series:
        x = x.dropna().to_numpy()
        half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
        return pd.Series(
            {"mean": x.mean(), "ci_low": x.mean() - half, "ci_high": x.mean() + half, "n": len(x)}
        )

    return df.groupby(by, observed=True, dropna=False)[value].apply(ci).unstack().reset_index()


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty_like(p)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def test_against(x: np.ndarray, value: float) -> dict:
    """One-sided Wilcoxon signed-rank test that subject scores exceed ``value``."""
    d = np.asarray(x, dtype=float) - value
    result = stats.wilcoxon(d, alternative="greater")
    return {"statistic": result.statistic, "p": result.pvalue, "mean_diff": d.mean()}


def test_paired(a: np.ndarray, b: np.ndarray) -> dict:
    """Two-sided Wilcoxon signed-rank test of paired subject scores a - b."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    result = stats.wilcoxon(d)
    return {"statistic": result.statistic, "p": result.pvalue, "mean_diff": d.mean()}


def comparisons(table: pd.DataFrame, tests: dict[str, tuple]) -> pd.DataFrame:
    """Named tests on a subject-wide table (one column per condition), Holm-corrected together.
    Each test is ("chance", column, level) or ("paired", column_a, column_b)."""
    rows = []
    for name, (kind, a, b) in tests.items():
        result = test_against(table[a], b) if kind == "chance" else test_paired(table[a], table[b])
        rows.append({"test": name, "kind": kind, **result})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p.to_numpy())
    return out
