import wandb
from matplotlib.figure import Figure
from omegaconf import DictConfig, OmegaConf

from ubm_cross_modal.config import resolve_path


def init_wandb(cfg: DictConfig, name: str | None = None, group: str | None = None, **kwargs):
    """Start a W&B run in the configured mode (online, offline, or disabled) with the resolved config."""
    return wandb.init(
        project=cfg.wandb.project,
        entity=cfg.wandb.entity,
        mode=cfg.wandb.mode,
        name=name,
        group=group or cfg.wandb.group,
        tags=list(cfg.wandb.tags),
        dir=resolve_path(cfg.paths.runs),
        config=OmegaConf.to_container(cfg, resolve=True),
        **kwargs,
    )


def log_figure(run, key: str, figure: Figure) -> None:
    run.log({key: wandb.Image(figure)})
