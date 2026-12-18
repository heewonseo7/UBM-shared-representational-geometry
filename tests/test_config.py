from ubm_cross_modal.config import (
    ROOT,
    create_dirs,
    load_config,
    load_config_from_cli,
    resolve_path,
)
from ubm_cross_modal.tracking import init_wandb


def test_load_config_merges_files_and_overrides(monkeypatch):
    monkeypatch.delenv("UBM_STORAGE", raising=False)
    cfg = load_config("similarity", overrides=["seed=7", "model.size=base"])
    assert cfg.seed == 7
    assert cfg.model.size == "base"
    assert cfg.dataset.id == "ds000117"
    assert cfg.dataset.version == "2.0.0"
    assert resolve_path(cfg.dataset.root) == ROOT / "data/raw/ds000117"
    assert cfg.experiment.name == "similarity"


def test_storage_from_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("UBM_STORAGE", str(tmp_path))
    cfg = load_config()
    assert resolve_path(cfg.dataset.root) == tmp_path / "data/raw/ds000117"
    assert resolve_path(cfg.paths.checkpoints) == tmp_path / "checkpoints"
    assert all(d.is_dir() and d.is_relative_to(tmp_path) for d in create_dirs(cfg))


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
