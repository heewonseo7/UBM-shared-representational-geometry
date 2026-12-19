"""Subject-level summaries and tests: subjects are the unit of inference."""

import numpy as np
import pandas as pd
from scipy import stats


def _mean_ci(x: np.ndarray) -> tuple[float, float, float]:
    half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), x.mean() - half, x.mean() + half


def summarize(df: pd.DataFrame, value: str, by: list[str]) -> pd.DataFrame:
    """Mean, SD and t-based 95% confidence interval over subjects."""

    def ci(x: pd.Series) -> pd.Series:
        x = x.dropna().to_numpy()
        mean, low, high = _mean_ci(x)
        sd = x.std(ddof=1)
        return pd.Series({"mean": mean, "sd": sd, "ci_low": low, "ci_high": high, "n": len(x)})

    return df.groupby(by, observed=True, dropna=False)[value].apply(ci).unstack().reset_index()


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty_like(p)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def _signed_rank(d: np.ndarray, alternative: str) -> dict:
    """Wilcoxon signed-rank test of subject differences with its effect sizes: Cohen's dz and
    the matched-pairs rank-biserial correlation (+1: every subject positive)."""
    result = stats.wilcoxon(d, alternative=alternative)
    ranks = stats.rankdata(np.abs(d[d != 0]))
    positive = ranks[d[d != 0] > 0].sum()
    mean, low, high = _mean_ci(d)
    return {
        "n": len(d),
        "mean_diff": mean,
        "sd_diff": d.std(ddof=1),
        "ci_low": low,
        "ci_high": high,
        "dz": mean / d.std(ddof=1),
        "rank_biserial": (2 * positive - ranks.sum()) / ranks.sum(),
        "n_positive": int((d > 0).sum()),
        "statistic": result.statistic,
        "p": result.pvalue,
    }


def test_against(x: np.ndarray, value: float) -> dict:
    """One-sided Wilcoxon signed-rank test that subject scores exceed ``value``."""
    return _signed_rank(np.asarray(x, dtype=float) - value, "greater")


def test_paired(a: np.ndarray, b: np.ndarray) -> dict:
    """Two-sided Wilcoxon signed-rank test of paired subject scores a - b."""
    return _signed_rank(np.asarray(a, dtype=float) - np.asarray(b, dtype=float), "two-sided")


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


def repeated_measures_correlation(df: pd.DataFrame, x: str, y: str, subject: str = "subject"):
    """Within-subject association of x and y over repeated measures (Bakdash & Marusich, 2017):
    Pearson correlation of subject-centred values, n - subjects - 1 degrees of freedom."""
    centred = df[[x, y]] - df.groupby(subject)[[x, y]].transform("mean")
    r = np.corrcoef(centred[x], centred[y])[0, 1]
    dof = len(df) - df[subject].nunique() - 1
    p = 2 * stats.t.sf(abs(r) * np.sqrt(dof / (1 - r**2)), dof)
    z, se = np.arctanh(r), 1 / np.sqrt(dof - 1)
    return {
        "r": r,
        "dof": dof,
        "p": p,
        "ci_low": np.tanh(z - 1.96 * se),
        "ci_high": np.tanh(z + 1.96 * se),
    }


def subject_correlations(df: pd.DataFrame, x: str, y: str, subject: str = "subject") -> dict:
    """Spearman correlation of x and y within each subject, tested over subjects (Fisher z,
    one-sample t): each subject contributes one value."""
    r = df.groupby(subject).apply(lambda d: stats.spearmanr(d[x], d[y]).statistic)
    z = np.arctanh(r.clip(-0.999, 0.999).to_numpy())
    mean, low, high = _mean_ci(z)
    result = stats.ttest_1samp(z, 0.0)
    return {
        "mean_r": np.tanh(mean),
        "ci_low": np.tanh(low),
        "ci_high": np.tanh(high),
        "n_positive": int((r > 0).sum()),
        "n": len(r),
        "t": result.statistic,
        "p": result.pvalue,
    }
