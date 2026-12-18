from ubm_cross_modal.config import ROOT, create_dirs, load_config, resolve_path
from ubm_cross_modal.tracking import init_wandb


def test_load_config_merges_files_and_overrides(monkeypatch):
    monkeypatch.delenv("UBM_STORAGE", raising=False)
    cfg = load_config(overrides=["seed=7", "preprocessing.sfreq=250"])
    assert cfg.seed == 7
    assert cfg.preprocessing.sfreq == 250
    assert cfg.dataset.id == "ds000117"
    assert cfg.dataset.version == "2.0.0"
    assert resolve_path(cfg.dataset.root) == ROOT / "data/raw/ds000117"


def test_storage_from_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("UBM_STORAGE", str(tmp_path))
    cfg = load_config()
    assert resolve_path(cfg.dataset.root) == tmp_path / "data/raw/ds000117"
    assert resolve_path(cfg.paths.checkpoints) == tmp_path / "checkpoints"
    assert resolve_path(cfg.preprocessing.output) == tmp_path / "data/processed/conventional"
    assert all(d.is_dir() and d.is_relative_to(tmp_path) for d in create_dirs(cfg))


def test_wandb_disabled_mode():
    run = init_wandb(load_config(overrides=["wandb.mode=disabled"]), name="test", group="ci")
    run.log({"value": 1.0})
    run.finish()
