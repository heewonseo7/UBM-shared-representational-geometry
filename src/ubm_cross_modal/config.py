import sys
from collections.abc import Sequence
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"


def load_config(
    experiment: str | None = None,
    overrides: Sequence[str] | None = None,
    config_dir: Path = CONFIG_DIR,
) -> DictConfig:
    """Merge default, data, model, and experiment YAML with dotlist overrides (e.g. "seed=1")."""
    paths = [config_dir / name for name in ("default.yaml", "data.yaml", "model.yaml")]
    if experiment is not None:
        paths.append(config_dir / "experiments" / f"{experiment}.yaml")
    configs = [OmegaConf.load(path) for path in paths]
    configs.append(OmegaConf.from_dotlist(list(overrides or [])))
    return OmegaConf.merge(*configs)


def resolve_path(path: str | Path) -> Path:
    path = Path(path).expanduser()
    return path if path.is_absolute() else (ROOT / path).resolve()


def create_dirs(cfg: DictConfig) -> list[Path]:
    keys = ("raw", "processed", "representations", "checkpoints", "runs", "figures")
    dirs = [resolve_path(cfg.paths[key]) for key in keys]
    for directory in dirs:
        directory.mkdir(parents=True, exist_ok=True)
    return dirs


def load_config_from_cli(argv: Sequence[str] | None = None) -> DictConfig:
    """Load config from CLI args, e.g. `experiment=similarity model.size=base seed=1`."""
    args = list(sys.argv[1:] if argv is None else argv)
    experiment = next((a.split("=", 1)[1] for a in args if a.startswith("experiment=")), None)
    overrides = [a for a in args if not a.startswith("experiment=")]
    return load_config(experiment, overrides)
