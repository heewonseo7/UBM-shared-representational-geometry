"""Figures of the seven experiments, the RSA-decoding relation and the CKA analysis, drawn from
saved subject-level tables (one row per subject and condition) in the style of
``figures.mplstyle``: means with t-based 95% confidence intervals over subjects, subjects as
points."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from ubm_cross_modal.stats import summarize

STYLE = Path(__file__).with_name("figures.mplstyle")
CHANCE = 1 / 3
GRAY = "#808080"
COLORS = {
    "pretrained": "#1F77B4",
    "random": "#D62728",
    "conventional": "#2CA02C",
    "extra": "#9467BD",
    "extra2": "#FF7F0E",
}
MARKERS = {"pretrained": "o", "random": "s", "conventional": "^", "extra": "D", "extra2": "v"}
LINES = {"pretrained": "-", "random": "--", "conventional": "-.", "extra": ":", "extra2": "-."}
LABELS = {"pretrained": "pretrained UBM", "random": "random UBM", "conventional": "conventional"}
DURATIONS = [0.5, 1, 2, 4, 8]


def pair_label(train: str, test: str) -> str:
    return f"{train.upper()} → {test.upper()}"


def save(fig: Figure, folder: Path, name: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with plt.style.context(STYLE):
        for suffix in (".pdf", ".svg", ".png"):
            fig.savefig(folder / f"{name}{suffix}")


def _chance(ax, level=CHANCE):
    ax.axhline(level, color=GRAY, lw=0.9, ls="--", zorder=1)


def _chance_handle():
    return plt.Line2D([], [], color=GRAY, ls="--", label="chance")


def _panel(ax, letter):
    ax.text(-0.02, 1.02, letter, transform=ax.transAxes, ha="right", va="bottom", fontsize=9,
            fontweight="bold")  # fmt: skip


def _summary(values) -> pd.Series:
    return summarize(pd.DataFrame({"v": np.asarray(values, float), "g": 0}), "v", ["g"]).iloc[0]


def _band(ax, df, x, value, model, label=None, ls=None, marker=None, color=None):
    s = summarize(df, value, [x]).sort_values(x)
    color = color or COLORS[model]
    ax.plot(s[x], s["mean"], ls=ls or LINES[model], marker=marker or MARKERS[model], ms=3.5,
            color=color, label=label or LABELS.get(model, model), zorder=3)  # fmt: skip
    ax.fill_between(s[x], s.ci_low, s.ci_high, color=color, alpha=0.20, lw=0, zorder=2)


def _points(ax, values, x, model, width=0.12, color=None, marker=None):
    """Subjects as jittered points; mean with its 95% confidence interval."""
    values = np.asarray(values, dtype=float)
    color, marker = color or COLORS[model], marker or MARKERS[model]
    s = _summary(values)
    jitter = np.random.default_rng(0).uniform(-width, width, len(values))
    ax.scatter(x + jitter, values, s=7, color=color, alpha=0.45, lw=0, marker=marker, zorder=2)
    ax.errorbar(x, s["mean"], yerr=[[s["mean"] - s.ci_low], [s.ci_high - s["mean"]]],
                fmt=marker, color=color, mec="black", mew=0.5, ms=5, lw=1.2, zorder=4)  # fmt: skip


def _handles(models):
    return [
        plt.Line2D([], [], color=COLORS[m], marker=MARKERS[m], ls=LINES[m], label=LABELS[m])
        for m in models
    ]


def within(main: pd.DataFrame, confusion: dict[str, pd.DataFrame]) -> Figure:
    """Figure 1: within-modality decoding by the pretrained UBM (main window and layer).
    ``main``: subject, modality, balanced_accuracy, macro_f1; ``confusion``: row-normalized
    confusion matrices (true x predicted) by modality."""
    with plt.style.context(STYLE):
        fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.3), width_ratios=[1, 1, 1.15, 1.15])
        metrics = [("balanced_accuracy", "balanced accuracy"), ("macro_f1", "macro F1")]
        for ax, (metric, label), letter in zip(axes[:2], metrics, "ab", strict=True):
            wide = main.pivot(index="subject", columns="modality", values=metric)
            for _, row in wide.iterrows():
                ax.plot([0, 1], row[["eeg", "meg"]], color=GRAY, lw=0.4, alpha=0.6, zorder=1)
            for x, m in enumerate(["eeg", "meg"]):
                _points(ax, wide[m], x, "pretrained", width=0.04)
            _chance(ax)
            ax.set(xticks=[0, 1], xticklabels=["EEG", "MEG"], xlim=(-0.5, 1.5),
                   ylim=(0.28, 0.65), ylabel=label, xlabel="trained and tested on")  # fmt: skip
            _panel(ax, letter)
        axes[1].legend(handles=_handles(["pretrained"]) + [_chance_handle()], loc="lower right")
        for ax, modality, letter in zip(axes[2:], ("eeg", "meg"), "cd", strict=True):
            matrix = confusion[modality]
            image = ax.imshow(matrix.to_numpy(), cmap="viridis", vmin=0, vmax=0.7)
            for (i, j), v in np.ndenumerate(matrix.to_numpy()):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if v < 0.45 else "black")  # fmt: skip
            names = [c[:4] + "." for c in matrix.columns]
            ax.set(xticks=range(3), yticks=range(3), xticklabels=names, yticklabels=names,
                   xlabel="predicted", ylabel="true", title=pair_label(modality, modality))  # fmt: skip
            ax.grid(False)
            _panel(ax, letter)
        fig.colorbar(image, ax=axes[3], shrink=0.8, label="share of true class")
    return fig


def cross(main: pd.DataFrame) -> Figure:
    """Figure 2: within- and cross-modality decoding, pretrained and random UBM (seeds averaged).
    ``main``: subject, model, train, test, variant, balanced_accuracy."""
    conditions = [
        ("eeg", "eeg", "raw"), ("eeg", "meg", "raw"), ("eeg", "meg", "aligned"),
        ("meg", "meg", "raw"), ("meg", "eeg", "raw"), ("meg", "eeg", "aligned"),
    ]  # fmt: skip
    with plt.style.context(STYLE):
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.6), width_ratios=[2.6, 1])
        for i, (train, test, variant) in enumerate(conditions):
            sel = main[(main.train == train) & (main.test == test) & (main.variant == variant)]
            for j, model in enumerate(["pretrained", "random"]):
                values = sel[sel.model == model].set_index("subject").balanced_accuracy
                _points(ax, values, i + (j - 0.5) * 0.36, model)
        ax.axvline(2.5, color="black", lw=0.6)
        _chance(ax)
        labels = [f"{pair_label(t, s)}\n{'' if t == s else v}" for t, s, v in conditions]
        ax.set(xticks=range(6), xticklabels=labels, ylabel="balanced accuracy")
        ax.legend(
            handles=_handles(["pretrained", "random"]) + [_chance_handle()], loc="upper right"
        )
        _panel(ax, "a")
        sel = main[(main.model == "pretrained") & (main.train != main.test)]
        for variant, model in (("raw", "extra"), ("aligned", "pretrained")):
            wide = sel[sel.variant == variant].pivot(
                index="subject", columns="train", values="balanced_accuracy"
            )
            bx.scatter(wide.eeg, wide.meg, s=14, color=COLORS[model], marker=MARKERS[model],
                       ec="black", lw=0.3, zorder=3, label=variant)  # fmt: skip
        low, high = 0.26, 0.43
        bx.plot([low, high], [low, high], color=GRAY, lw=0.8, ls=":")
        bx.axhline(CHANCE, color=GRAY, ls="--", lw=0.9)
        bx.axvline(CHANCE, color=GRAY, ls="--", lw=0.9)
        bx.set(xlim=(low, high), ylim=(low, high), aspect="equal", title="pretrained UBM",
               xlabel="EEG → MEG", ylabel="MEG → EEG")  # fmt: skip
        bx.legend(loc="upper left", fontsize=6)
        _panel(bx, "b")
    return fig


def layers(scores: pd.DataFrame, tests: pd.DataFrame) -> Figure:
    """Figure 3: decoding across layers. ``scores``: subject, model, train, test, variant, layer,
    balanced_accuracy; ``tests``: train, test, variant, layer, p_holm of pretrained - random."""
    pairs = [("eeg", "eeg"), ("meg", "meg"), ("eeg", "meg"), ("meg", "eeg")]
    with plt.style.context(STYLE):
        fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.4), sharey=True)
        for ax, (train, test), letter in zip(axes, pairs, "abcd", strict=True):
            sel = scores[(scores.train == train) & (scores.test == test)]
            variants = ["raw"] if train == test else ["raw", "aligned"]
            for model in ("pretrained", "random"):
                for variant in variants:
                    aligned = variant == "aligned"
                    _band(ax, sel[(sel.model == model) & (sel.variant == variant)], "layer",
                          "balanced_accuracy", model,
                          label=f"{LABELS[model]}{', aligned' if aligned else ''}",
                          ls=":" if aligned else LINES[model],
                          marker="x" if aligned else MARKERS[model])  # fmt: skip
            for variant, y in (("raw", 0.575), ("aligned", 0.56)):
                t = tests[
                    (tests.train == train) & (tests.test == test) & (tests.variant == variant)
                ]
                significant = t[t.p_holm < 0.05].layer
                ax.scatter(significant, np.full(len(significant), y), marker="*" if variant == "raw" else "+",
                           s=16, color="black", lw=0.8)  # fmt: skip
            _chance(ax)
            ax.set(
                title=pair_label(train, test),
                xlabel="layer",
                xticks=[0, 3, 6, 9, 12],
                ylim=(0.3, 0.59),
            )
            _panel(ax, letter)
        axes[0].set_ylabel("balanced accuracy")
        marks = [plt.Line2D([], [], marker="*", color="black", ls="", label="pretrained > random, Holm p < .05"),
                 plt.Line2D([], [], marker="+", color="black", ls="", label="same, aligned")]  # fmt: skip
        handles, _ = axes[2].get_legend_handles_labels()
        fig.legend(handles=handles + marks + [_chance_handle()], loc="outside lower center",
                   ncol=4, fontsize=6)  # fmt: skip
    return fig


def baselines(sources: pd.DataFrame, differences: pd.DataFrame) -> Figure:
    """Figure 4: pretrained UBM, each random seed and conventional features (within-modality,
    main window), and paired subject differences. ``sources``: subject, source, modality,
    balanced_accuracy; ``differences``: subject, modality, comparison, difference."""
    order = [("pretrained", "pretrained", 1.0), ("random0", "random", 1.0), ("random1", "random", 0.7),
             ("random2", "random", 0.45), ("conventional", "conventional", 1.0)]  # fmt: skip
    with plt.style.context(STYLE):
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.7), width_ratios=[1.5, 1])
        for i, modality in enumerate(["eeg", "meg"]):
            sel = sources[sources.modality == modality]
            for j, (source, model, alpha) in enumerate(order):
                values = sel[sel.source == source].set_index("subject").balanced_accuracy
                _points(
                    ax, values, i * 6 + j, model, width=0.15, color=to_rgba(COLORS[model], alpha)
                )
            ax.text(i * 6 + 2, 0.735, pair_label(modality, modality), ha="center")
        _chance(ax)
        ax.set(
            xticks=[j + 6 * i for i in range(2) for j in range(5)],
            ylabel="balanced accuracy",
            ylim=(0.22, 0.77),
        )
        ax.set_xticklabels(
            ["pre.", "rand. 0", "rand. 1", "rand. 2", "conv."] * 2, rotation=45, ha="right"
        )
        ax.legend(handles=_handles(["pretrained", "random", "conventional"]) + [_chance_handle()],
                  loc="lower center", ncol=4, fontsize=6)  # fmt: skip
        _panel(ax, "a")
        comparisons = list(dict.fromkeys(differences.comparison))
        for i, comparison in enumerate(comparisons):
            for j, (modality, model) in enumerate((("eeg", "extra"), ("meg", "extra2"))):
                d = differences[
                    (differences.comparison == comparison) & (differences.modality == modality)
                ]
                _points(bx, d.difference, i + (j - 0.5) * 0.35, model, width=0.07)
        bx.axhline(0, color=GRAY, lw=0.9, ls="--")
        bx.set(xticks=range(len(comparisons)), ylabel="paired difference, balanced accuracy")
        bx.set_xticklabels([c.replace(" - ", " −\n") for c in comparisons])
        bx.legend(handles=[plt.Line2D([], [], color=COLORS[m], marker=MARKERS[m], ls="", label=label)
                           for m, label in (("extra", "EEG"), ("extra2", "MEG"))], loc="lower left")  # fmt: skip
        _panel(bx, "b")
    return fig


def durations(scores: pd.DataFrame, subsets: pd.DataFrame, soa: float) -> Figure:
    """Figure 5: decoding by window length (within-modality, main layer), and the pretrained UBM
    split by whether the next stimulus shares the trial's category. ``scores``: subject, model,
    modality, duration, balanced_accuracy; ``subsets``: subject, modality, duration, neighbor,
    balanced_accuracy; ``soa``: shortest stimulus onset asynchrony (s)."""
    neighbors = [("concordant", "extra", "next stimulus: same category"),
                 ("discordant", "extra2", "next stimulus: other category")]  # fmt: skip
    with plt.style.context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(6.0, 4.6), sharex=True)
        for col, modality in enumerate(["eeg", "meg"]):
            ax, bx = axes[0, col], axes[1, col]
            for model in ("pretrained", "random", "conventional"):
                _band(ax, scores[(scores.model == model) & (scores.modality == modality)],
                      "duration", "balanced_accuracy", model)  # fmt: skip
            for neighbor, model, label in neighbors:
                _band(bx, subsets[(subsets.modality == modality) & (subsets.neighbor == neighbor)],
                      "duration", "balanced_accuracy", model, label=label)  # fmt: skip
            for a in (ax, bx):
                a.axvspan(soa, 9, color=GRAY, alpha=0.12, lw=0, zorder=0)
                _chance(a)
                a.set(xscale="log", xlim=(0.42, 9))
                a.set_xticks(DURATIONS, ["0.5", "1", "2", "4", "8"])
                a.minorticks_off()
            ax.set_title(pair_label(modality, modality))
            bx.set_xlabel("window from stimulus onset (s)")
            _panel(ax, "ab"[col])
            _panel(bx, "cd"[col])
        axes[0, 0].set_ylabel("balanced accuracy")
        axes[1, 0].set_ylabel("balanced accuracy, pretrained UBM")
        shade = Patch(color=GRAY, alpha=0.25, label="next stimulus can be in window")
        axes[0, 1].legend(handles=_handles(["pretrained", "random", "conventional"]) + [shade, _chance_handle()],
                          loc="upper right", fontsize=6)  # fmt: skip
        axes[1, 1].legend(loc="lower left", fontsize=6)
    return fig


def motor(scores: pd.DataFrame, references: pd.DataFrame, leakage: pd.DataFrame) -> Figure:
    """Figure 6: motor-response control and leakage from outside the window. ``scores``: subject,
    model, modality, duration, balanced_accuracy on trials whose single response comes 0.1 s or
    more after the 0.5-s window; ``references``: subject, reference, balanced_accuracy of
    behaviour-only decoders; ``leakage``: subject, model, modality, duration, balanced_accuracy
    for the next stimulus's category, model "current_category" being its reference."""
    with plt.style.context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), width_ratios=[1, 1, 1.3])
        refs = list(dict.fromkeys(references.reference))
        for ax, modality, letter in zip(axes[:2], ("eeg", "meg"), "ab", strict=True):
            for model in ("pretrained", "random", "conventional"):
                _band(ax, scores[(scores.model == model) & (scores.modality == modality)],
                      "duration", "balanced_accuracy", model)  # fmt: skip
            for reference, model in zip(refs, ("extra", "extra2"), strict=False):
                s = _summary(references[references.reference == reference].balanced_accuracy)
                ax.axhspan(s.ci_low, s.ci_high, color=COLORS[model], alpha=0.20, lw=0)
                ax.axhline(s["mean"], color=COLORS[model], lw=1.0, ls=LINES[model])
            _chance(ax)
            ax.set(title=pair_label(modality, modality), xlabel="window from stimulus onset (s)",
                   xticks=[0.5, 1, 2], ylim=(0.3, 0.7))  # fmt: skip
            _panel(ax, letter)
        axes[0].set_ylabel("balanced accuracy")
        behaviour = [plt.Line2D([], [], color=COLORS[m], ls=LINES[m], label=r)
                     for m, r in zip(("extra", "extra2"), refs, strict=False)]  # fmt: skip
        axes[1].legend(handles=_handles(["pretrained", "random", "conventional"]) + behaviour + [_chance_handle()],
                       loc="upper right", fontsize=5.5)  # fmt: skip
        cx = axes[2]
        groups = [(m, d) for m in ("pretrained", "random", "conventional") for d in (0.5, 1.0)]
        for i, (model, duration) in enumerate(groups):
            for j, modality in enumerate(["eeg", "meg"]):
                part = leakage[
                    (leakage.model == model)
                    & (leakage.duration == duration)
                    & (leakage.modality == modality)
                ]
                _points(cx, part.balanced_accuracy, i + (j - 0.5) * 0.36, model, width=0.06,
                        marker="o" if modality == "eeg" else "s")  # fmt: skip
        s = _summary(leakage[leakage.model == "current_category"].balanced_accuracy)
        cx.axhspan(s.ci_low, s.ci_high, color=COLORS["extra"], alpha=0.20, lw=0)
        cx.axhline(s["mean"], color=COLORS["extra"], ls=":", label="current category only")
        _chance(cx)
        cx.set(xticks=range(len(groups)), ylabel="balanced accuracy, next stimulus",
               title="next stimulus's category (EEG ●, MEG ■)")  # fmt: skip
        cx.set_xticklabels([f"{m[:4]}.\n{d:g} s" for m, d in groups], fontsize=6)
        cx.legend(
            handles=[cx.get_legend_handles_labels()[0][0], _chance_handle()],
            loc="upper right",
            fontsize=6,
        )
        _panel(cx, "c")
    return fig


def rsa(diagonal: pd.DataFrame, nulls: pd.DataFrame, matrices: pd.DataFrame) -> Figure:
    """Figure 7: EEG/MEG representational similarity. ``diagonal``: subject, model, control,
    layer, rho, rho_shifted (matching layers; conventional at layer 0); ``nulls``: control,
    layer, null_95 (pretrained, mean over subjects); ``matrices``: model, control, eeg_layer,
    meg_layer, rho (mean over subjects)."""
    controls = [
        ("same_trial", "same trial"),
        ("cross_presentation", "other presentation of the image"),
    ]
    with plt.style.context(STYLE):
        fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.8), width_ratios=[1.4, 1, 1])
        for row, (control, title) in enumerate(controls):
            ax = axes[row, 0]
            sel = diagonal[diagonal.control == control]
            for model in ("pretrained", "random"):
                part = sel[sel.model == model]
                _band(ax, part, "layer", "rho", model)
                _band(ax, part, "layer", "rho_shifted", model, label=f"{LABELS[model]}, time-shifted pairs",
                      ls=":", marker="x", color=to_rgba(COLORS[model], 0.6))  # fmt: skip
            _points(ax, sel[sel.model == "conventional"].rho, 14.5, "conventional", width=0.15)
            null = nulls[nulls.control == control].sort_values("layer")
            ax.plot(
                null.layer,
                null.null_95,
                color=GRAY,
                ls="--",
                lw=0.9,
                label="shuffled-trial 95th pct.",
            )
            ax.axhline(0, color="black", lw=0.6)
            ax.set(title=title, ylabel="EEG–MEG RDM Spearman ρ", xticks=[0, 3, 6, 9, 12, 14.5])
            ax.set_xticklabels(["0", "3", "6", "9", "12", "conv."])
            ax.set_xlabel("layer")
            _panel(ax, "ad"[row])
            ax.set_xlim(-0.8, 15.3)
            grids = {m: matrices[(matrices.model == m) & (matrices.control == control)]
                     .pivot(index="eeg_layer", columns="meg_layer", values="rho").to_numpy()
                     for m in ("pretrained", "random")}  # fmt: skip
            grid, diff = grids["pretrained"], grids["pretrained"] - grids["random"]
            signed = grid.min() < 0
            bound = np.abs(grid).max()
            image = axes[row, 1].imshow(grid, origin="lower", cmap="RdBu_r" if signed else "viridis",
                                        vmin=-bound if signed else 0, vmax=bound)  # fmt: skip
            fig.colorbar(image, ax=axes[row, 1], shrink=0.75, label="ρ")
            bound = np.abs(diff).max()
            image = axes[row, 2].imshow(
                diff, origin="lower", cmap="RdBu_r", vmin=-bound, vmax=bound
            )
            fig.colorbar(image, ax=axes[row, 2], shrink=0.75, label="Δρ")
            letters = "bc" if row == 0 else "ef"
            for ax, name, letter in zip(
                axes[row, 1:], ("pretrained UBM", "pretrained − random"), letters, strict=True
            ):
                ax.set(
                    xlabel="MEG layer",
                    ylabel="EEG layer",
                    xticks=[0, 6, 12],
                    yticks=[0, 6, 12],
                    title=name,
                )
                ax.grid(False)
                _panel(ax, letter)
        handles, _ = axes[0, 0].get_legend_handles_labels()
        conventional = plt.Line2D(
            [], [], color=COLORS["conventional"], marker="^", ls="", label="conventional"
        )
        axes[0, 0].legend(handles=handles + [conventional], fontsize=5.5, loc="upper left")
    return fig


def rsa_decoding(
    layers_: pd.DataFrame, correlations: pd.DataFrame, axes_: list | None = None
) -> Figure:
    """Figure 8: matching-layer EEG/MEG RSA against cross-modality decoding across layers.
    ``layers_``: subject, model, layer, rsa_same, rsa_cross, cross_decoding; ``correlations``:
    subject, model, pairing, r (within-subject Spearman correlation over layers); ``axes_``: the
    two x columns and their labels (default: the RSA columns)."""
    axes_ = axes_ or [
        ("rsa_same", "RSA, same trial (ρ)"),
        ("rsa_cross", "RSA, other presentation (ρ)"),
    ]
    with plt.style.context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), width_ratios=[1, 1, 1.2])
        for ax, (x, xlabel), letter in zip(axes[:2], axes_, "ab", strict=True):
            for model in ("pretrained", "random"):
                m = layers_[layers_.model == model].groupby("layer")[[x, "cross_decoding"]].mean()
                ax.plot(m[x], m.cross_decoding, ls=LINES[model], marker=MARKERS[model],
                        color=COLORS[model], label=LABELS[model], ms=3.5)  # fmt: skip
                for layer in (0, 6, 12):
                    ax.annotate(str(layer), (m[x][layer], m.cross_decoding[layer]), fontsize=6,
                                xytext=(3, 3), textcoords="offset points")  # fmt: skip
            _chance(ax)
            ax.set(xlabel=xlabel, ylabel="cross-modality decoding\n(aligned, mean of directions)")
            _panel(ax, letter)
        axes[0].legend(
            handles=axes[0].get_legend_handles_labels()[0] + [_chance_handle()],
            loc="lower right",
            fontsize=6,
        )
        cx = axes[2]
        pairings = list(dict.fromkeys(correlations.pairing))
        for i, pairing in enumerate(pairings):
            for j, model in enumerate(["pretrained", "random"]):
                part = correlations[
                    (correlations.pairing == pairing) & (correlations.model == model)
                ]
                _points(cx, part.r, i + (j - 0.5) * 0.36, model, width=0.07)
        cx.axhline(0, color=GRAY, ls="--", lw=0.9)
        cx.set(
            xticks=range(len(pairings)),
            ylabel="Spearman r over layers\n(one per subject)",
            ylim=(-1.05, 1.05),
        )
        cx.set_xticklabels(pairings, fontsize=6, rotation=30, ha="right")
        _panel(cx, "c")
    return fig


def channels(scores: pd.DataFrame) -> Figure:
    """Figure S2: within-modality decoding with channels kept vs averaged. ``scores``: subject,
    model, readout ("channels" or "mean"; conventional: none), train, layer, balanced_accuracy."""
    with plt.style.context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.6), sharey=True)
        for ax, modality, letter in zip(axes, ("eeg", "meg"), "ab", strict=True):
            sel = scores[scores.train == modality]
            for model in ("pretrained", "random"):
                for readout, faded in (("channels", False), ("mean", True)):
                    part = sel[(sel.model == model) & (sel.readout == readout)]
                    _band(ax, part, "layer", "balanced_accuracy", model,
                          label=f"{LABELS[model]}, channels kept" if readout == "channels"
                          else f"{LABELS[model]}, averaged",
                          ls=":" if faded else "-",
                          color=to_rgba(COLORS[model], 0.55) if faded else None)  # fmt: skip
            conventional = sel[sel.model == "conventional"].balanced_accuracy
            _points(ax, conventional, 15, "conventional", width=0.4)
            _chance(ax)
            ax.set(title=f"{modality.upper()} → {modality.upper()}", xlabel="layer",
                   xticks=[0, 6, 12, 15], xlim=(-1.2, 16.5))  # fmt: skip
            ax.set_xticklabels(["0", "6", "12", "conv."])
            _panel(ax, letter)
        axes[0].set_ylabel("balanced accuracy")
        handles, _ = axes[0].get_legend_handles_labels()
        conventional = plt.Line2D([], [], color=COLORS["conventional"], marker="^", ls="",
                                  label=LABELS["conventional"])  # fmt: skip
        fig.legend(handles=[*handles, conventional, _chance_handle()], loc="outside lower center",
                   ncol=3, fontsize=6)  # fmt: skip
    return fig


def cka(diagonal: pd.DataFrame, matrices: pd.DataFrame) -> Figure:
    """CKA figure: EEG/MEG debiased CKA. ``diagonal``: subject, model, control, layer, cka
    (matching layers; conventional at layer 0); ``matrices``: model, control, eeg_layer,
    meg_layer, cka (mean over subjects)."""
    controls = [
        ("same_trial", "same trial"),
        ("cross_presentation", "other presentation"),
        ("within_category", "within category"),
    ]
    with plt.style.context(STYLE):
        fig, axes = plt.subplots(3, 3, figsize=(7.2, 7.2), width_ratios=[1.4, 1, 1])
        for row, (control, title) in enumerate(controls):
            ax = axes[row, 0]
            sel = diagonal[diagonal.control == control]
            for model in ("pretrained", "random"):
                _band(ax, sel[sel.model == model], "layer", "cka", model)
            _points(ax, sel[sel.model == "conventional"].cka, 14.5, "conventional", width=0.15)
            ax.axhline(0, color="black", lw=0.6)
            ax.set(title=title, ylabel="EEG–MEG debiased CKA", xticks=[0, 3, 6, 9, 12, 14.5])
            ax.set_xticklabels(["0", "3", "6", "9", "12", "conv."])
            ax.set_xlabel("layer")
            _panel(ax, "adg"[row])
            ax.set_xlim(-0.8, 15.3)
            grids = {m: matrices[(matrices.model == m) & (matrices.control == control)]
                     .pivot(index="eeg_layer", columns="meg_layer", values="cka").to_numpy()
                     for m in ("pretrained", "random")}  # fmt: skip
            grid, diff = grids["pretrained"], grids["pretrained"] - grids["random"]
            signed = grid.min() < 0
            bound = np.abs(grid).max()
            image = axes[row, 1].imshow(grid, origin="lower", cmap="RdBu_r" if signed else "viridis",
                                        vmin=-bound if signed else 0, vmax=bound)  # fmt: skip
            fig.colorbar(image, ax=axes[row, 1], shrink=0.75, label="CKA")
            bound = np.abs(diff).max()
            image = axes[row, 2].imshow(
                diff, origin="lower", cmap="RdBu_r", vmin=-bound, vmax=bound
            )
            fig.colorbar(image, ax=axes[row, 2], shrink=0.75, label="ΔCKA")
            for ax, name, letter in zip(
                axes[row, 1:], ("pretrained UBM", "pretrained − random"), ("bc", "ef", "hi")[row],
                strict=True,
            ):
                ax.set(
                    xlabel="MEG layer",
                    ylabel="EEG layer",
                    xticks=[0, 6, 12],
                    yticks=[0, 6, 12],
                    title=name,
                )
                ax.grid(False)
                _panel(ax, letter)
        handles, _ = axes[0, 0].get_legend_handles_labels()
        conventional = plt.Line2D(
            [], [], color=COLORS["conventional"], marker="^", ls="", label="conventional"
        )
        axes[0, 0].legend(handles=handles + [conventional], fontsize=5.5, loc="upper left")
    return fig


def cka_pooling(pooling: pd.DataFrame) -> Figure:
    """CKA pooling figure: EEG/MEG debiased CKA of the channel-kept read-out against the average
    over channels and time patches. ``pooling``: subject, model, pooling, control, layer, cka."""
    controls = [
        ("same_trial", "same trial"),
        ("cross_presentation", "other presentation"),
        ("within_category", "within category"),
    ]
    with plt.style.context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
        for ax, (control, title), letter in zip(axes, controls, "abc", strict=True):
            sel = pooling[pooling.control == control]
            for model in ("pretrained", "random"):
                part = sel[sel.model == model]
                _band(ax, part[part.pooling == "mean"], "layer", "cka", model,
                      label=f"{LABELS[model]}, average")  # fmt: skip
                _band(ax, part[part.pooling == "channels"], "layer", "cka", model,
                      label=f"{LABELS[model]}, channel-kept", ls=":", marker="x",
                      color=to_rgba(COLORS[model], 0.6))  # fmt: skip
            ax.axhline(0, color="black", lw=0.6)
            ax.set(title=title, xlabel="layer", xticks=sorted(pooling.layer.unique()))
            _panel(ax, letter)
        axes[0].set_ylabel("EEG–MEG debiased CKA")
        axes[0].legend(fontsize=5.5, loc="upper left")
    return fig


def _paired(ax, table, xs, width):
    """Grey lines joining each subject's points across the columns of ``table`` (one row per
    subject), placed with the same jitter as ``_points``."""
    jitter = np.random.default_rng(0).uniform(-width, width, len(table))
    for (_, row), j in zip(table.iterrows(), jitter, strict=True):
        ax.plot(np.asarray(xs) + j, row.to_numpy(float), color=GRAY, lw=0.4, alpha=0.5, zorder=1)


def cka_summary(
    diagonal: pd.DataFrame, parts: pd.DataFrame, pooling: pd.DataFrame, layer: int
) -> Figure:
    """CKA summary figure at the main layer (conventional features: their only layer).
    ``diagonal``: subject, model, control, layer, cka (matching layers); ``parts``: subject,
    model, layer, drift, stimulus, trial_level (time-shifted decomposition); ``pooling``:
    subject, model, pooling, control, layer, cka (matching layers, layers of the channel-kept
    read-out)."""
    models = ["pretrained", "random", "conventional"]
    offsets = dict(zip(models, (-0.25, 0.0, 0.25), strict=True))
    width = 0.06

    def main(df):
        return df[(df.layer == layer) | ((df.model == "conventional") & (df.layer == 0))]

    with plt.style.context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), width_ratios=[1, 1.4, 1],
                                 layout="constrained")  # fmt: skip
        ax = axes[0]
        controls = [("same_trial", "same trial"), ("cross_presentation", "other pres.")]
        sel = main(diagonal)
        for i, (control, _) in enumerate(controls):
            table = sel[sel.control == control].pivot_table(index="subject", columns="model",
                                                            values="cka")[models]  # fmt: skip
            _paired(ax, table, [i + offsets[m] for m in models], width)
            for m in models:
                _points(ax, table[m], i + offsets[m], m, width=width)
        ax.axhline(0, color="black", lw=0.6)
        ax.set(xticks=range(len(controls)), ylabel="EEG–MEG debiased CKA", xlim=(-0.5, 1.5))
        ax.set_xticklabels([label for _, label in controls])
        ax.legend(handles=_handles(models), fontsize=5.5, loc="upper right")
        _panel(ax, "a")

        ax = axes[1]
        components = [("drift", "drift"), ("stimulus", "stimulus"), ("trial_level", "trial-level")]
        sel = main(parts)
        for i, (component, _) in enumerate(components):
            table = sel.pivot_table(index="subject", columns="model", values=component)[models]
            _paired(ax, table, [i + offsets[m] for m in models], width)
            for m in models:
                _points(ax, table[m], i + offsets[m], m, width=width)
        ax.axhline(0, color="black", lw=0.6)
        ax.set(xticks=range(len(components)), ylabel="CKA component", xlim=(-0.5, 2.5),
               title="time-shifted split")  # fmt: skip
        ax.set_xticklabels([label for _, label in components])
        _panel(ax, "b")

        ax = axes[2]
        pools = ["mean", "channels"]
        sel = pooling[(pooling.layer == layer) & (pooling.control == "cross_presentation")]
        for i, m in enumerate(["pretrained", "random"]):
            table = sel[sel.model == m].pivot_table(index="subject", columns="pooling",
                                                    values="cka")[pools]  # fmt: skip
            xs = [i - 0.17, i + 0.17]
            _paired(ax, table, xs, width)
            _points(ax, table["mean"], xs[0], m, width=width)
            _points(ax, table["channels"], xs[1], m, width=width, marker="D",
                    color=to_rgba(COLORS[m], 0.6))  # fmt: skip
        ax.axhline(0, color="black", lw=0.6)
        ax.set(xticks=[0, 1], xlim=(-0.5, 1.5), ylabel="EEG–MEG debiased CKA",
               title="pooling")  # fmt: skip
        ax.set_xticklabels(["pretrained", "random"])
        pooled = [plt.Line2D([], [], color=GRAY, marker=k, ls="", label=v)
                  for k, v in (("o", "average"), ("D", "channels kept"))]  # fmt: skip
        ax.legend(handles=pooled, fontsize=5.5, loc="center right")
        _panel(ax, "c")
    return fig
