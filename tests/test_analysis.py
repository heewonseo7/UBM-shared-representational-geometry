import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from ubm_cross_modal import rsa, stats
from ubm_cross_modal.config import load_config
from ubm_cross_modal.decoding import decode, make_folds, score


@pytest.fixture
def design():
    rng = np.random.default_rng(0)
    n_stimuli = 60
    stimulus = np.repeat(np.arange(n_stimuli), 2)
    y = np.repeat(np.array(["famous", "unfamiliar", "scrambled"])[np.arange(n_stimuli) % 3], 2)
    signal = (y[:, None] == np.array(["famous", "unfamiliar", "scrambled"])).astype(float)
    eeg = np.hstack([signal, rng.normal(size=(len(y), 5))]) + rng.normal(0, 0.3, (len(y), 8))
    meg = 3.0 * eeg[:, ::-1] + 5.0  # same information, other scale, offset and coordinates
    return y, stimulus, {"eeg": eeg, "meg": meg}


@pytest.fixture
def cfg():
    return load_config(overrides=["analysis.alphas=[1.0,10.0]"]).analysis


def test_folds_group_stimuli_and_stratify(design):
    y, stimulus, _ = design
    folds = make_folds(y, stimulus, 5, seed=0)
    assert pd.Series(folds).groupby(stimulus).nunique().max() == 1
    counts = pd.crosstab(folds, y)
    assert (counts.max() - counts.min()).max() <= 2


def test_decode_within_and_cross(design, cfg):
    y, stimulus, features = design
    folds = make_folds(y, stimulus, 5, seed=0)
    predictions = decode(features, y, stimulus, folds, cfg, seed=0)
    assert set(map(tuple, predictions[["train", "test"]].drop_duplicates().to_numpy())) == {
        ("eeg", "eeg"), ("eeg", "meg"), ("meg", "eeg"), ("meg", "meg"),
    }  # fmt: skip
    assert set(predictions[predictions.train == predictions.test].variant) == {"raw"}
    assert predictions.groupby(["train", "test", "variant"]).size().eq(len(y)).all()
    scores = score(predictions, ["train", "test", "variant"]).set_index(
        ["train", "test", "variant"]
    )
    assert scores.loc[("eeg", "eeg", "raw"), "balanced_accuracy"] > 0.9


def test_decode_without_cross(design, cfg):
    y, stimulus, features = design
    folds = make_folds(y, stimulus, 5, seed=0)
    predictions = decode(features, y, stimulus, folds, cfg, seed=0, cross=False)
    assert (predictions.train == predictions.test).all()


def test_ranked_rdms_give_spearman():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(20, 6)), rng.normal(size=(20, 4))
    ra, rb = rsa.rank_matrix(rsa.rdm(a)), rsa.rank_matrix(rsa.rdm(b))
    expected = spearmanr(rsa.upper(rsa.rdm(a)), rsa.upper(rsa.rdm(b))).statistic
    assert rsa.upper(ra) @ rsa.upper(rb) == pytest.approx(expected)
    order = rng.permutation(20)
    permuted = spearmanr(rsa.upper(rsa.rdm(a)), rsa.upper(rsa.rdm(b[order]))).statistic
    assert rsa.upper(ra) @ rsa.upper(rb[np.ix_(order, order)]) == pytest.approx(permuted)


def test_compare_controls():
    rng = np.random.default_rng(2)
    n = 30
    trials = pd.DataFrame(
        {"stimulus": np.repeat(np.arange(n // 2), 2), "run": 1, "onset": np.arange(n, dtype=float)}
    )
    shared = rng.normal(size=(n, 1, 10))
    eeg = shared + rng.normal(0, 0.1, shared.shape)
    meg = shared + rng.normal(0, 0.1, shared.shape)
    matrix, null = rsa.compare(eeg, meg, trials, n_permutations=50, seed=0)
    first, second = rsa.presentation_pairs(trials)
    assert (trials.stimulus[first].to_numpy() == trials.stimulus[second].to_numpy()).all()
    same = null.set_index("control").loc["same_trial"]
    assert same.rho > 0.8 and same.p < 0.05 and abs(same.null_mean) < 0.1
    assert set(matrix.control) == {"same_trial", "cross_presentation"}


def test_holm_and_summary():
    assert np.allclose(stats.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    df = pd.DataFrame({"g": ["a"] * 4, "v": [1.0, 2.0, 3.0, 4.0]})
    row = stats.summarize(df, "v", ["g"]).iloc[0]
    assert row["mean"] == 2.5 and row.ci_low < 2.5 < row.ci_high
