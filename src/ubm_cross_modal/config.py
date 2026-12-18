from collections.abc import Sequence
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"


def load_config(overrides: Sequence[str] | None = None) -> DictConfig:
    """Merge default.yaml, data.yaml and experiments.yaml with dotlist overrides (e.g. "seed=1")."""
    names = ("default.yaml", "data.yaml", "experiments.yaml")
    configs = [OmegaConf.load(CONFIG_DIR / name) for name in names]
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
