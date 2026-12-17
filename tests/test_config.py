from ubm_cross_modal.config import load_config, load_config_from_cli
from ubm_cross_modal.tracking import init_wandb


def test_load_config_merges_files_and_overrides():
    cfg = load_config("similarity", overrides=["seed=7", "model.size=base"])
    assert cfg.seed == 7
    assert cfg.model.size == "base"
    assert cfg.dataset.id == "ds000117"
    assert cfg.dataset.version == "2.0.0"
    assert cfg.dataset.root == "data/raw/ds000117"
    assert cfg.experiment.name == "similarity"


def test_all_experiment_configs_load():
    for name in ("similarity", "decoding", "controls"):
        assert load_config(name).experiment.name == name


def test_load_config_from_cli():
    cfg = load_config_from_cli(["experiment=decoding", "seed=3", "wandb.mode=disabled"])
    assert cfg.experiment.cv_folds == 5
    assert cfg.seed == 3
    assert cfg.wandb.mode == "disabled"


def test_wandb_disabled_mode():
    run = init_wandb(load_config(overrides=["wandb.mode=disabled"]), name="test", group="ci")
    run.log({"value": 1.0})
    run.finish()
