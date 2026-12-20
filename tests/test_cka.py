import numpy as np
import pandas as pd

from ubm_cross_modal import cka


def test_cka_identity_invariance_and_independence():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 30))
    Q, _ = np.linalg.qr(rng.normal(size=(30, 30)))
    assert np.isclose(cka.cka(X, X), 1.0)
    assert np.isclose(cka.cka(X, 3.0 * X @ Q), 1.0)  # rotation and isotropic scaling
    assert abs(cka.cka(X, rng.normal(size=(200, 50)))) < 0.05


def test_compare_matches_pairwise():
    rng = np.random.default_rng(1)
    trials = pd.DataFrame(
        {"stimulus": np.tile(np.arange(25), 2), "category": 0, "run": 1, "onset": np.arange(50.0)}
    )
    eeg, meg = rng.normal(size=(50, 3, 8)), rng.normal(size=(50, 2, 12))
    out = cka.compare(eeg, meg, trials).query("control == 'same_trial'")
    assert len(out) == 3 * 2
    value = out.query("eeg_layer == 2 and meg_layer == 1").cka.item()
    assert np.isclose(value, cka.cka(eeg[:, 2], meg[:, 1]))


def test_compare_controls():
    rng = np.random.default_rng(2)
    n_images, n_layers = 60, 2
    stimulus = np.tile(np.arange(n_images), 2)
    category = stimulus % 3
    trials = pd.DataFrame(
        {
            "stimulus": stimulus,
            "category": category,
            "run": 1,
            "onset": np.arange(2 * n_images, dtype=float),
        }
    )
    image = rng.normal(size=(n_images, 20))[stimulus] + 3.0 * np.eye(3, 20)[category]
    noise = rng.normal(size=(2 * n_images, 20))  # shared by EEG and MEG on the same trial
    eeg = np.stack([(image + noise) @ rng.normal(size=(20, 16)) for _ in range(n_layers)], 1)
    meg = np.stack([(image + noise) @ rng.normal(size=(20, 24)) for _ in range(n_layers)], 1)
    out = cka.compare(eeg, meg, trials)
    assert set(out.control) == {"same_trial", "cross_presentation", "within_category"}
    assert len(out) == 3 * n_layers * n_layers
    means = out.groupby("control").cka.mean()
    assert means.same_trial > means.cross_presentation > 0  # shared trial noise adds
    assert means.within_category > 0  # image-specific structure beyond category


def test_time_controls():
    rng = np.random.default_rng(3)
    n_images = 120
    stimulus = rng.permutation(np.repeat(np.arange(n_images), 2))
    trials = pd.DataFrame(
        {
            "stimulus": stimulus,
            "category": stimulus % 3,
            "run": np.repeat([1, 2], n_images),
            "onset": np.arange(2 * n_images, dtype=float),
        }
    )
    image = rng.normal(size=(n_images, 20))[stimulus]
    drift = np.cumsum(rng.normal(size=(2 * n_images, 20)), axis=0) / 5  # slow, shared
    eeg = np.stack([(image + drift) @ rng.normal(size=(20, 16))], 1)
    meg = np.stack([(image + drift) @ rng.normal(size=(20, 24))], 1)
    out = cka.time_controls(eeg, meg, trials).set_index("control")
    assert set(out.columns) == {"layer", "cka_matched", "cka_shifted", "n_items"}
    for control in ("same_trial", "cross_presentation"):
        assert out.loc[control, "cka_matched"] > out.loc[control, "cka_shifted"] > 0
