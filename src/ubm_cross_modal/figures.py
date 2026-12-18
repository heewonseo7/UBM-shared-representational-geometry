"""Figures of the seven experiments from subject-level score tables (one row per subject and
condition); means with 95% confidence intervals over subjects."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from ubm_cross_modal.stats import summarize

CHANCE = 1 / 3
COLORS = {
    "pretrained": "#1f4e79",
    "random": "#8c8c8c",
    "conventional": "#c55a11",
    "response_time": "#7030a0",
}
PAIRS = [("eeg", "eeg"), ("meg", "meg"), ("eeg", "meg"), ("meg", "eeg")]
STYLE = {
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
}


def pair_label(train: str, test: str) -> str:
    return f"{train.upper()} → {test.upper()}"


def save(fig: Figure, folder: Path, name: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        fig.savefig(folder / f"{name}{suffix}", bbox_inches="tight")


def _band(ax, df, x, value, color, label, style="-"):
    s = summarize(df, value, [x]).sort_values(x)
    ax.plot(s[x], s["mean"], style, color=color, label=label, lw=1.2, marker="o", ms=2.5)
    ax.fill_between(s[x], s.ci_low, s.ci_high, color=color, alpha=0.2, lw=0)


def _chance(ax, level=CHANCE):
    ax.axhline(level, color="k", lw=0.6, ls=":", zorder=0)


def _points(ax, values, x, color, jitter=0.08):
    values = np.asarray(values)
    rng = np.random.default_rng(0)
    ax.scatter(
        x + rng.uniform(-jitter, jitter, len(values)), values, s=5, color=color, alpha=0.5, lw=0
    )
    mean = values.mean()
    half = 1.96 * values.std(ddof=1) / np.sqrt(len(values))
    ax.errorbar(x, mean, yerr=half, fmt="o", color=color, ms=4, capsize=2, lw=1, zorder=3)


def within_cross(scores: pd.DataFrame, metric: str = "balanced_accuracy") -> Figure:
    """Experiments 1-2: decoding at the main layer for each train → test pair; cross-modal
    pairs raw and with label-free alignment. ``scores``: model in pretrained / random."""
    conditions = [(t, s, "raw") for t, s in PAIRS] + [(t, s, "aligned") for t, s in PAIRS[2:]]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6.0, 2.6))
        for i, (train, test, variant) in enumerate(conditions):
            for j, model in enumerate(["pretrained", "random"]):
                sel = scores[
                    (scores.train == train) & (scores.test == test) & (scores.variant == variant)
                ]
                values = sel[sel.model == model].groupby("subject")[metric].mean()
                _points(ax, values, i + (j - 0.5) * 0.35, COLORS[model])
        _chance(ax)
        labels = [
            pair_label(t, s) + ("\naligned" if v == "aligned" else "") for t, s, v in conditions
        ]
        ax.set_xticks(range(len(conditions)), labels)
        ax.set_ylabel(metric.replace("_", " "))
        handles = [
            plt.Line2D([], [], marker="o", ls="", color=COLORS[m], label=m)
            for m in ("pretrained", "random")
        ]
        ax.legend(handles=handles, frameon=False, loc="upper right")
    return fig


def layers(scores: pd.DataFrame, metric: str = "balanced_accuracy") -> Figure:
    """Experiment 3: decoding across layers, pretrained and random (seeds averaged)."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.0), sharey=True)
        for ax, (train, test) in zip(axes, PAIRS, strict=True):
            sel = scores[(scores.train == train) & (scores.test == test)]
            for model in ("pretrained", "random"):
                for variant, style in (("raw", "-"), ("aligned", "--")):
                    part = sel[(sel.model == model) & (sel.variant == variant)]
                    if len(part):
                        part = part.groupby(["subject", "layer"], as_index=False)[metric].mean()
                        label = model + (" (aligned)" if variant == "aligned" else "")
                        _band(ax, part, "layer", metric, COLORS[model], label, style)
            _chance(ax)
            ax.set(title=pair_label(train, test), xlabel="layer")
        axes[0].set_ylabel(metric.replace("_", " "))
        axes[1].legend(frameon=False, loc="lower right", fontsize=6)
    return fig


def baselines(scores: pd.DataFrame, metric: str = "balanced_accuracy") -> Figure:
    """Experiment 4: pretrained, each random seed, and conventional features."""
    conditions = [
        ("eeg", "eeg", "raw"),
        ("meg", "meg", "raw"),
        ("eeg", "meg", "aligned"),
        ("meg", "eeg", "aligned"),
    ]
    sources = list(dict.fromkeys(scores.source))
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6.0, 2.6))
        width = 0.8 / len(sources)
        for i, (train, test, variant) in enumerate(conditions):
            sel = scores[
                (scores.train == train) & (scores.test == test) & (scores.variant == variant)
            ]
            for j, source in enumerate(sources):
                values = sel[sel.source == source][metric]
                if len(values):
                    color = COLORS["random" if source.startswith("random") else source]
                    _points(
                        ax, values, i + (j - (len(sources) - 1) / 2) * width, color, jitter=0.03
                    )
        _chance(ax)
        ax.set_xticks(
            range(len(conditions)),
            [pair_label(t, s) + ("\naligned" if v == "aligned" else "") for t, s, v in conditions],
        )
        ax.set_ylabel(metric.replace("_", " "))
        ax.set_title("left to right: " + ", ".join(sources), loc="left")
    return fig


def durations(
    scores: pd.DataFrame, subsets: pd.DataFrame, metric: str = "balanced_accuracy"
) -> Figure:
    """Experiment 5: decoding by window length (top), and for the pretrained model by the next
    stimulus' category: concordant or discordant (bottom)."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(5.0, 4.0), sharex=True, sharey="row")
        for col, modality in enumerate(("eeg", "meg")):
            ax = axes[0, col]
            sel = scores[(scores.train == modality) & (scores.test == modality)]
            for model in ("pretrained", "random"):
                part = (
                    sel[sel.model == model]
                    .groupby(["subject", "duration"], as_index=False)[metric]
                    .mean()
                )
                _band(ax, part, "duration", metric, COLORS[model], model)
            _chance(ax)
            ax.set_title(pair_label(modality, modality))
            ax = axes[1, col]
            sel = subsets[(subsets.train == modality) & (subsets.test == modality)]
            for neighbor, style in (("concordant", "-"), ("discordant", "--")):
                part = sel[sel.neighbor == neighbor]
                _band(
                    ax,
                    part,
                    "duration",
                    metric,
                    COLORS["pretrained"],
                    f"next stimulus {neighbor}",
                    style,
                )
            _chance(ax)
            ax.set_xlabel("window from onset (s)")
            ax.set_xscale("log", base=2)
            ax.set_xticks([0.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
        axes[0, 0].set_ylabel(metric.replace("_", " "))
        axes[1, 0].set_ylabel(metric.replace("_", " ") + "\n(pretrained)")
        axes[0, 0].legend(frameon=False)
        axes[1, 0].legend(frameon=False)
    return fig


def motor(scores: pd.DataFrame, metric: str = "balanced_accuracy") -> Figure:
    """Experiment 6: matched trials (response after the pre-response window), windows from
    stimulus onset; response time alone as a reference."""
    rt = scores[scores.model == "response_time"][metric]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(5.0, 2.2), sharey=True)
        for ax, modality in zip(axes, ("eeg", "meg"), strict=True):
            sel = scores[(scores.train == modality) & (scores.test == modality)]
            for model in ("pretrained", "random", "conventional"):
                part = (
                    sel[sel.model == model]
                    .groupby(["subject", "duration"], as_index=False)[metric]
                    .mean()
                )
                if len(part):
                    _band(ax, part, "duration", metric, COLORS[model], model)
            mean = rt.mean()
            ax.axhspan(mean - 1.96 * rt.std(ddof=1) / np.sqrt(len(rt)), mean + 1.96 * rt.std(ddof=1) / np.sqrt(len(rt)),
                       color=COLORS["response_time"], alpha=0.15, lw=0, label="response time only")  # fmt: skip
            _chance(ax)
            ax.set(
                title=pair_label(modality, modality),
                xlabel="window from onset (s)",
                xticks=[0.5, 1, 2],
            )
        axes[0].set_ylabel(metric.replace("_", " "))
        axes[0].legend(frameon=False)
    return fig


def rsa_layers(null: pd.DataFrame) -> Figure:
    """Experiment 7: EEG/MEG RSA of matching layers on the same trials and across
    presentations; dotted: the shuffled-trial null (95th percentile)."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(5.0, 2.2), sharey=True)
        for ax, control in zip(axes, ("same_trial", "cross_presentation"), strict=True):
            sel = null[null.control == control]
            for model in ("pretrained", "random"):
                part = (
                    sel[sel.model == model]
                    .groupby(["subject", "layer"], as_index=False)[["rho", "null_95"]]
                    .mean()
                )
                _band(ax, part, "layer", "rho", COLORS[model], model)
                s = part.groupby("layer").null_95.mean()
                ax.plot(s.index, s.values, ":", color=COLORS[model], lw=0.8)
            conventional = sel[sel.model == "conventional"].rho
            if len(conventional):
                _points(ax, conventional, 13.5, COLORS["conventional"], jitter=0.15)
            ax.axhline(0, color="k", lw=0.6, zorder=0)
            ax.set(title=control.replace("_", " "), xlabel="layer (conventional at right)")
        axes[0].set_ylabel("EEG/MEG RDM Spearman ρ")
        axes[0].legend(frameon=False)
    return fig


def rsa_cross_layer(matrices: pd.DataFrame) -> Figure:
    """Experiment 7: EEG layer x MEG layer RSA averaged over subjects."""
    controls = ("same_trial", "cross_presentation")
    models = ("pretrained", "random")
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            len(models), len(controls), figsize=(6.4, 4.8), constrained_layout=True
        )
        for row, model in enumerate(models):
            for col, control in enumerate(controls):
                sel = matrices[(matrices.model == model) & (matrices.control == control)]
                grid = sel.groupby(["eeg_layer", "meg_layer"]).rho.mean().unstack()
                ax = axes[row, col]
                image = ax.imshow(grid.to_numpy(), origin="lower", cmap="viridis")
                fig.colorbar(image, ax=ax, shrink=0.8, label="ρ")
                ax.set(
                    title=f"{model}, {control.replace('_', ' ')}",
                    xlabel="MEG layer",
                    ylabel="EEG layer",
                )
    return fig
