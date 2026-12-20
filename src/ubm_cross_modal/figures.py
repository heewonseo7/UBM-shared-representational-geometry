"""Main and supplementary figures, drawn from the saved subject-level tables in results/summary in
the style of ``figures.mplstyle``: subjects as points, means with t-based 95% confidence intervals
over subjects. ``python -m ubm_cross_modal.figures`` redraws them all into results/figures_final and
the two compact report figures into results/figures_report."""

from pathlib import Path

import matplotlib

if __name__ == "__main__":
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ubm_cross_modal.stats import summarize

STYLE = Path(__file__).with_name("figures.mplstyle")
CHANCE = 1 / 3
GRAY = "#808080"
DARK = "#404040"
COLORS = {
    "pretrained": "#1F77B4",
    "random": "#D62728",
    "conventional": "#2CA02C",
    "concordant": "#9467BD",
    "discordant": "#FF7F0E",
}
MARKERS = {
    "pretrained": "o",
    "random": "s",
    "conventional": "^",
    "concordant": "D",
    "discordant": "v",
}
LINES = {
    "pretrained": "-",
    "random": "--",
    "conventional": "-.",
    "concordant": ":",
    "discordant": "-.",
}
LABELS = {
    "pretrained": "Pretrained UBM",
    "random": "Random UBM (3 seeds)",
    "conventional": "Conventional features",
    "concordant": "Next stimulus, same category",
    "discordant": "Next stimulus, other category",
}
MODELS = ["pretrained", "random", "conventional"]
UBM = ["pretrained", "random"]
BEHAVIOUR = {"response time only": (GRAY, ":", "D"), "response time + hand": (DARK, "-.", "v")}
MODALITY_MARKERS = {"eeg": "o", "meg": "s"}
CATEGORIES = ["famous", "unfamiliar", "scrambled"]
DURATIONS = [0.5, 1, 2, 4, 8]
LAYER_TICKS = [0, 3, 6, 9, 12]
ACCURACY = "Balanced accuracy"
TRANSFER_LIMITS = (0.24, 0.6)


def pair_label(train: str, test: str) -> str:
    return f"{train.upper()} → {test.upper()}"


def save(fig: Figure, folder: Path, name: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with plt.style.context(STYLE):
        for suffix in (".pdf", ".svg", ".png"):
            fig.savefig(folder / f"{name}{suffix}")


def _mosaic(layout, figsize=None, parent=None, **kwargs):
    """Named axes on a figure (or subfigure ``parent``); single-letter names get panel labels."""
    fig = parent or plt.figure(figsize=figsize)
    axes = fig.subplot_mosaic(layout, **kwargs)
    for name, ax in axes.items():
        if len(name) == 1:
            ax.annotate(name, (0, 1), xycoords="axes fraction", xytext=(0, 4),
                        textcoords="offset points", ha="left", va="baseline",
                        fontsize=8, fontweight="bold")  # fmt: skip
    return fig, axes


def _legend(ax, handles=None, loc="best", **kwargs):
    legend = ax.legend(handles=handles, loc=loc, **kwargs)
    legend.get_frame().set_linewidth(0.5)


def _chance(ax, level=CHANCE):
    ax.axhline(level, color=GRAY, lw=0.8, ls="--", zorder=1)


def _chance_handle(label="Chance"):
    return Line2D([], [], color=GRAY, ls="--", lw=0.8, label=label)


def _handle(key, label=None, ls=None, marker=None, color=None, **kwargs):
    return Line2D([], [], color=color or COLORS[key], marker=marker or MARKERS[key],
                  ls=LINES[key] if ls is None else ls, label=label or LABELS[key], **kwargs)  # fmt: skip


def _summary(values) -> pd.Series:
    return summarize(pd.DataFrame({"v": np.asarray(values, float), "g": 0}), "v", ["g"]).iloc[0]


def _band(ax, df, x, value, key, ls=None, marker=None, color=None, **kwargs):
    s = summarize(df, value, [x]).sort_values(x)
    color = color or COLORS[key]
    ax.plot(s[x], s["mean"], ls=LINES[key] if ls is None else ls, marker=marker or MARKERS[key],
            color=color, zorder=3, **kwargs)  # fmt: skip
    ax.fill_between(s[x], s.ci_low, s.ci_high, color=color, alpha=0.15, lw=0, zorder=2)
    return s


def _points(ax, values, x, key=None, width=0.1, color=None, marker=None, summary=None):
    """Subjects as jittered points; mean with its 95% confidence interval (``summary``: a row with
    mean, ci_low and ci_high, if not the t-based interval over ``values``)."""
    values = np.asarray(values, dtype=float)
    color, marker = color or COLORS[key], marker or MARKERS[key]
    s = _summary(values) if summary is None else summary
    jitter = np.random.default_rng(0).uniform(-width, width, len(values))
    ax.scatter(x + jitter, values, s=5, color=color, alpha=0.4, lw=0, marker=marker, zorder=2)
    ax.errorbar(x, s["mean"], yerr=[[s["mean"] - s.ci_low], [s.ci_high - s["mean"]]],
                fmt=marker, color=color, mec="black", mew=0.4, ms=4.5, lw=1, zorder=4)  # fmt: skip


def _reference(ax, values, color, ls):
    s = _summary(values)
    ax.axhspan(s.ci_low, s.ci_high, color=color, alpha=0.15, lw=0, zorder=1)
    ax.axhline(s["mean"], color=color, lw=0.9, ls=ls, zorder=1)


def _categorical(ax, labels, **kwargs):
    ax.set_xticks(range(len(labels)), labels, **kwargs)
    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.grid(axis="x", visible=False)


def _models(ax, df, value, sources):
    """Within-modality scores by model or source, EEG and MEG side by side, one grey line per
    subject. ``sources``: (column, name, model, alpha) per x position."""
    step = len(sources) + 1
    for i, modality in enumerate(["eeg", "meg"]):
        sel = df[(df.train == modality) & (df.test == modality)]
        wide = pd.concat({name: sel[sel[col] == name].set_index("subject")[value]
                          for col, name, _, _ in sources}, axis=1)  # fmt: skip
        xs = i * step + np.arange(len(sources))
        for _, row in wide.iterrows():
            ax.plot(xs, row.to_numpy(), color=GRAY, lw=0.25, alpha=0.5, zorder=1)
        for x, (_, name, model, alpha) in zip(xs, sources, strict=True):
            _points(ax, wide[name], x, model, width=0.08, color=to_rgba(COLORS[model], alpha))
    _chance(ax)
    ax.set_xticks([(len(sources) - 1) / 2, step + (len(sources) - 1) / 2], ["EEG", "MEG"])
    ax.set_xlim(-0.6, 2 * step - 1.4)
    ax.grid(axis="x", visible=False)


def _layers(ax, df, model, variants=("raw",)):
    for variant in variants:
        aligned = variant == "aligned"
        _band(ax, df[(df.model == model) & (df.variant == variant)], "layer", "balanced_accuracy",
              model, ls=":" if aligned else None, marker="x" if aligned else None)  # fmt: skip
    ax.set(xticks=LAYER_TICKS, xlabel="Layer")


def _transfer(ax, df, models=UBM):
    """Within- and cross-modality decoding at the main window and layer."""
    conditions = [("eeg", "eeg", "raw"), ("eeg", "meg", "raw"), ("eeg", "meg", "aligned"),
                  ("meg", "meg", "raw"), ("meg", "eeg", "raw"), ("meg", "eeg", "aligned")]  # fmt: skip
    for i, (train, test, variant) in enumerate(conditions):
        sel = df[(df.train == train) & (df.test == test) & (df.variant == variant)]
        for j, model in enumerate(models):
            values = sel[sel.model == model].set_index("subject").balanced_accuracy
            _points(ax, values, i + (j - (len(models) - 1) / 2) * 0.3, model, width=0.06)
    ax.axvline(2.5, color="black", lw=0.5)
    _chance(ax)
    labels = [
        pair_label(t, s) + ("" if t == s else f"\n{v.capitalize()}") for t, s, v in conditions
    ]
    _categorical(ax, labels)
    ax.set(ylabel=ACCURACY, ylim=TRANSFER_LIMITS)


def _confusion(ax, table, modality):
    matrix = (table[table.modality == modality]
              .pivot(index="true", columns="predicted", values="share")
              .loc[CATEGORIES, CATEGORIES].to_numpy())  # fmt: skip
    image = ax.imshow(matrix, cmap="viridis", vmin=0, vmax=0.7)
    for (i, j), v in np.ndenumerate(matrix):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6,
                color="white" if v < 0.45 else "black")  # fmt: skip
    names = [c.capitalize() for c in CATEGORIES]
    ax.set_xticks(range(3), names, rotation=30, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(3), names)
    ax.set(title=pair_label(modality, modality), xlabel="Predicted category")
    ax.grid(False)
    return image


def within(main, layered, layer_tests, confusion, readouts) -> Figure:
    """Figure 1: within-modality decoding, pretraining and pooling. ``main``: subject, model, train,
    test, balanced_accuracy (1 s, layer 12; seeds averaged); ``layered``: the same over layers;
    ``layer_tests``: train, test, variant, layer, p_holm of pretrained - random; ``confusion``:
    modality, true, predicted, share (pretrained UBM); ``readouts``: subject, model, readout
    ("channels" or "mean"), train, layer, balanced_accuracy."""
    stars = Line2D([], [], marker="*", color="black", ls="", ms=5,
                   label="Pretrained > random,\nHolm p < .05")  # fmt: skip
    kept = Line2D([], [], color=DARK, marker="o", mfc="white", label="Channels kept")
    averaged = Line2D([], [], color=DARK, marker="o", alpha=0.4, label="Channels averaged")
    with plt.style.context(STYLE):
        fig = plt.figure(figsize=(7.2, 4.9))
        top, bottom = fig.subfigures(2, 1)
        _, ax = _mosaic([["a", "a", "b", "c"]], parent=top)
        ax |= _mosaic([["d", "e", "f", "g"]], parent=bottom)[1]
        for name in "bcde":
            ax[name].sharey(ax["a"])
        _models(ax["a"], main, "balanced_accuracy", [("model", m, m, 1.0) for m in MODELS])
        ax["a"].set(ylabel=ACCURACY, ylim=(0.29, 0.8), title="1-s window, layer 12")
        for name, modality in (("b", "eeg"), ("c", "meg")):
            sel = layered[(layered.train == modality) & (layered.test == modality)]
            for model in UBM:
                _layers(ax[name], sel, model)
            pre = summarize(sel[sel.model == "pretrained"], "balanced_accuracy", ["layer"])
            t = layer_tests[(layer_tests.train == modality) & (layer_tests.test == modality)]
            upper = pre.set_index("layer").ci_high.loc[t[t.p_holm < 0.05].layer]
            ax[name].scatter(upper.index, upper + 0.018, marker="*", s=10, color="black", lw=0)
            _chance(ax[name])
            ax[name].set_title(pair_label(modality, modality))
        for name, modality in (("d", "eeg"), ("e", "meg")):
            sel = readouts[readouts.train == modality]
            for model in UBM:
                part = sel[sel.model == model]
                _band(ax[name], part[part.readout == "mean"], "layer", "balanced_accuracy", model,
                      alpha=0.4)  # fmt: skip
                _band(ax[name], part[part.readout == "channels"], "layer", "balanced_accuracy",
                      model, mfc="white")  # fmt: skip
            conventional = main[(main.model == "conventional") & (main.train == modality)
                                & (main.test == modality)]  # fmt: skip
            _points(ax[name], conventional.balanced_accuracy, 15.5, "conventional", width=0.4)
            _chance(ax[name])
            ax[name].set_xticks([0, 6, 12, 15.5], ["0", "6", "12", "Conv."])
            ax[name].set(xlim=(-1.2, 17), xlabel="Layer", title=pair_label(modality, modality))
        ax["d"].set_ylabel(ACCURACY)
        for name in "bce":
            ax[name].tick_params(labelleft=False)
        image = _confusion(ax["f"], confusion, "eeg")
        _confusion(ax["g"], confusion, "meg")
        ax["f"].set_ylabel("True category")
        ax["g"].tick_params(labelleft=False)
        bottom.colorbar(image, ax=[ax["f"], ax["g"]], shrink=0.75, label="Share of true category")
        _legend(ax["a"], [_handle(m) for m in MODELS] + [_chance_handle()], "upper left", ncol=2)
        _legend(ax["b"], [stars], "upper left")
        _legend(ax["d"], [kept, averaged], "upper left")
    return fig


def cross(main, layered) -> Figure:
    """Figure 2: cross-modality generalization. ``main``: subject, model, train, test, variant,
    balanced_accuracy (1 s, layer 12); ``layered``: the same over layers."""
    with plt.style.context(STYLE):
        fig, ax = _mosaic([["a", "a"], ["b", "c"]], (7.2, 4.6), height_ratios=[1.1, 1])
        _transfer(ax["a"], main)
        ax["a"].set_title("1-s window, layer 12")
        for name, (train, test) in (("b", ("eeg", "meg")), ("c", ("meg", "eeg"))):
            sel = layered[(layered.train == train) & (layered.test == test)]
            for model in UBM:
                _layers(ax[name], sel, model, ("raw", "aligned"))
            _chance(ax[name])
            ax[name].set_title(pair_label(train, test))
        ax["c"].sharey(ax["b"])
        ax["b"].set(ylabel=ACCURACY, ylim=(0.31, 0.38))
        ax["c"].tick_params(labelleft=False)
        _legend(ax["a"], [_handle(m, ls="") for m in UBM] + [_chance_handle()], "upper right")
        _legend(ax["c"], [
            _handle("pretrained", "Pretrained, raw"),
            _handle("pretrained", "Pretrained, label-free aligned", ls=":", marker="x"),
            _handle("random", "Random, raw"),
            _handle("random", "Random, label-free aligned", ls=":", marker="x"),
        ], "upper center", ncol=2)  # fmt: skip
    return fig


def temporal(durations, neighbors, soa, motor, behaviour) -> Figure:
    """Figure 3: window length, the next stimulus and motor responses (within-modality, layer 12).
    ``durations``: subject, model, train, duration, balanced_accuracy; ``neighbors``: subject,
    train, duration, neighbor, balanced_accuracy (pretrained UBM); ``soa``: shortest onset
    asynchrony (s); ``motor``: subject, model, modality, duration, balanced_accuracy on trials with
    one press at least 0.1 s after the 0.5-s window; ``behaviour``: subject, reference,
    balanced_accuracy."""
    rows = [("a", "b", "All trials"), ("c", "d", "Split by next stimulus"),
            ("e", "f", "Single-response trials")]  # fmt: skip
    with plt.style.context(STYLE):
        fig, ax = _mosaic([[left, right] for left, right, _ in rows], (7.2, 6.4),
                          sharex=True, sharey=True)  # fmt: skip
        for left, right, heading in rows:
            ax[left].set_ylabel(heading)
            for name, modality in ((left, "eeg"), (right, "meg")):
                if left == "a":
                    for model in MODELS:
                        sel = durations[(durations.model == model) & (durations.train == modality)]
                        _band(ax[name], sel, "duration", "balanced_accuracy", model)
                    ax[name].set_title(modality.upper())
                elif left == "c":
                    for neighbor in ("concordant", "discordant"):
                        sel = neighbors[
                            (neighbors.train == modality) & (neighbors.neighbor == neighbor)
                        ]
                        _band(ax[name], sel, "duration", "balanced_accuracy", neighbor)
                else:
                    for reference, (color, ls, _) in BEHAVIOUR.items():
                        _reference(ax[name], behaviour[behaviour.reference == reference]
                                   .balanced_accuracy, color, ls)  # fmt: skip
                    for model in MODELS:
                        sel = motor[(motor.model == model) & (motor.modality == modality)]
                        _band(ax[name], sel, "duration", "balanced_accuracy", model)
                    ax[name].axvspan(0.71, 9, facecolor="none", edgecolor="#dcdcdc", hatch="///",
                                     lw=0, zorder=0)  # fmt: skip
                if left != "e":
                    ax[name].axvspan(soa, 9, color=GRAY, alpha=0.12, lw=0, zorder=0)
                _chance(ax[name])
        ax["a"].set(xscale="log", xlim=(0.42, 9), ylim=(0.3, 0.7))
        ax["a"].set_xticks(DURATIONS, ["0.5", "1", "2", "4", "8"])
        ax["a"].minorticks_off()
        for name in "ef":
            ax[name].set_xlabel("Window from stimulus onset (s)")
        fig.supylabel(ACCURACY, fontsize=7)
        shade = Patch(color=GRAY, alpha=0.25, label="Next stimulus can be in the window")
        _legend(ax["a"], [_handle(m) for m in MODELS] + [shade, _chance_handle()], "upper right")
        _legend(ax["c"], [_handle("concordant"), _handle("discordant"), shade], "upper right")
        _legend(ax["e"], [
            *[Patch(facecolor=to_rgba(c, 0.15), edgecolor=c, ls=ls, label=f"{r.capitalize()} (behaviour)")
              for r, (c, ls, _) in BEHAVIOUR.items()],
            Patch(facecolor="none", edgecolor="#dcdcdc", hatch="///",
                  label="Window can include the response"),
        ], "upper right")  # fmt: skip
    return fig


def geometry(rsa, cross_layer) -> Figure:
    """Figure 4: EEG–MEG representational geometry. ``rsa``: subject, model, control, layer,
    rho_matched, rho_shifted, null_95 (conventional at layer 0); ``cross_layer``: model, control,
    eeg_layer, meg_layer, rho (mean over subjects)."""
    controls = [("same_trial", "Same trial"), ("cross_presentation", "Other presentation")]
    with plt.style.context(STYLE):
        fig = plt.figure(figsize=(7.2, 4.6))
        top, bottom = fig.subfigures(2, 1, height_ratios=[1.3, 1])
        _, ax = _mosaic([["a", "b"]], parent=top)
        ax |= _mosaic([["c", "d", "e", "f"]], parent=bottom)[1]
        for name, (control, title) in zip("ab", controls, strict=True):
            sel = rsa[rsa.control == control]
            for model in UBM:
                part = sel[sel.model == model]
                _band(ax[name], part, "layer", "rho_matched", model)
                _band(ax[name], part, "layer", "rho_shifted", model, ls=":", marker="x",
                      color=to_rgba(COLORS[model], 0.6))  # fmt: skip
            _points(ax[name], sel[sel.model == "conventional"].rho_matched, 14.5, "conventional",
                    width=0.2)  # fmt: skip
            null = sel[sel.model == "pretrained"].groupby("layer").null_95.mean()
            ax[name].plot(null.index, null.to_numpy(), color=GRAY, ls="--", lw=0.8)
            ax[name].axhline(0, color="black", lw=0.5)
            ax[name].set_xticks(LAYER_TICKS + [14.5], [*map(str, LAYER_TICKS), "Conv."])
            ax[name].set(title=title, xlabel="Layer", xlim=(-0.8, 15.4))
        ax["a"].set_ylabel("EEG–MEG RDM correlation (ρ)")
        grids = {(m, c): cross_layer[(cross_layer.model == m) & (cross_layer.control == c)]
                 .pivot(index="eeg_layer", columns="meg_layer", values="rho").to_numpy()
                 for m in UBM for c, _ in controls}  # fmt: skip
        vmax = max(grids["pretrained", c].max() for c, _ in controls)
        diffs = {c: grids["pretrained", c] - grids["random", c] for c, _ in controls}
        bound = max(np.abs(d).max() for d in diffs.values())
        for (left, right), cmap, values, limits, label in (
            ("cd", "viridis", {c: grids["pretrained", c] for c, _ in controls}, (0, vmax),
             "ρ, pretrained UBM"),
            ("ef", "RdBu_r", diffs, (-bound, bound), "Δρ, pretrained − random"),
        ):  # fmt: skip
            for name, (control, title) in zip((left, right), controls, strict=True):
                image = ax[name].imshow(values[control], origin="lower", cmap=cmap,
                                        vmin=limits[0], vmax=limits[1])  # fmt: skip
                ax[name].set(title=title, xticks=[0, 6, 12], yticks=[0, 6, 12], xlabel="MEG layer")
                ax[name].grid(False)
            ax[left].set_ylabel("EEG layer")
            ax[right].tick_params(labelleft=False)
            bottom.colorbar(image, ax=[ax[left], ax[right]], shrink=0.9, label=label)
        _legend(ax["a"], [
            _handle("pretrained"),
            _handle("random"),
            _handle("conventional", ls=""),
            Line2D([], [], color=GRAY, ls=":", marker="x", label="Time-shifted pairs"),
            _chance_handle("Shuffled-trial 95th percentile"),
        ], "upper left")  # fmt: skip
    return fig


def rsa_components(parts, correlations) -> Figure:
    """Figure 5: what the RSA alignment consists of, and whether it tracks cross-modality
    decoding. ``parts``: subject, model, layer, drift, stimulus, trial_level; ``correlations``:
    subject, model, pairing, r (Spearman over layers)."""
    components = [("drift", "Drift"), ("stimulus", "Stimulus-specific"),
                  ("trial_level", "Trial-level")]  # fmt: skip
    with plt.style.context(STYLE):
        fig, ax = _mosaic([["a", "b", "c", "d"]], (7.2, 2.6), width_ratios=[1.15, 1.15, 1.15, 2.3])
        for name, (component, title) in zip("abc", components, strict=True):
            for i, model in enumerate(MODELS):
                layer = 0 if model == "conventional" else 12
                values = parts[(parts.model == model) & (parts.layer == layer)][component]
                _points(ax[name], values, i, model, width=0.12)
            ax[name].axhline(0, color=GRAY, lw=0.8, ls="--")
            _categorical(ax[name], ["", "", ""])
            ax[name].tick_params(axis="x", length=0)
            ax[name].set_title(title)
        ax["a"].set_ylabel("RSA component (ρ)")
        pairings = list(dict.fromkeys(correlations.pairing))
        for i, pairing in enumerate(pairings):
            for j, model in enumerate(UBM):
                part = correlations[
                    (correlations.pairing == pairing) & (correlations.model == model)
                ]
                _points(ax["d"], part.r, i + (j - 0.5) * 0.3, model, width=0.06)
        ax["d"].axhline(0, color=GRAY, ls="--", lw=0.8)
        labels = [p.replace(" RSA", "").replace("-modality", "").replace("-presentation", " pres.")
                  .replace("-", " ").capitalize() for p in pairings]  # fmt: skip
        _categorical(ax["d"], labels, fontsize=6)
        ax["d"].set(ylabel="Spearman r over layers", ylim=(-1.05, 1.05),
                    title="RSA vs decoding across layers")  # fmt: skip
        _legend(ax["b"], [_handle(m, m.capitalize(), ls="") for m in MODELS], "upper left")
    return fig


def rsa_cka(rsa, rsa_parts, cka_time, cka_parts) -> Figure:
    """Figure 6: RSA and debiased CKA side by side. Matching-layer EEG–MEG alignment on matched
    and time-shifted pairs, and its parts at layer 12 (conventional: its only layer). ``rsa``,
    ``cka_time``: subject, model, control, layer, {rho,cka}_matched, {rho,cka}_shifted;
    ``rsa_parts``, ``cka_parts``: subject, model, layer, drift, stimulus, trial_level."""
    controls = [("same_trial", "Same trial"), ("cross_presentation", "Other presentation")]
    parts = [("drift", "Drift"), ("stimulus", "Stimulus-\nspecific"),
             ("trial_level", "Trial-\nlevel")]  # fmt: skip
    rows = [("abc", rsa, rsa_parts, "rho", "EEG–MEG RSA (ρ)"),
            ("def", cka_time, cka_parts, "cka", "EEG–MEG debiased CKA")]  # fmt: skip
    with plt.style.context(STYLE):
        fig, ax = _mosaic("abc;def", (7.2, 4.8), width_ratios=[1, 1, 1.1])
        for names, table, split, value, ylabel in rows:
            for name, (control, title) in zip(names[:2], controls, strict=True):
                sel = table[table.control == control]
                for model in UBM:
                    part = sel[sel.model == model]
                    _band(ax[name], part, "layer", f"{value}_matched", model)
                    _band(ax[name], part, "layer", f"{value}_shifted", model, ls=":", marker="x",
                          color=to_rgba(COLORS[model], 0.6))  # fmt: skip
                _points(ax[name], sel[sel.model == "conventional"][f"{value}_matched"], 14.5,
                        "conventional", width=0.2)  # fmt: skip
                ax[name].axhline(0, color="black", lw=0.5)
                ax[name].set_xticks(LAYER_TICKS + [14.5], [*map(str, LAYER_TICKS), "Conv."])
                ax[name].set(xlim=(-0.8, 15.4), xlabel="Layer" if names == "def" else None)
                if names == "abc":
                    ax[name].set_title(title)
            ax[names[0]].set_ylabel(ylabel)
            c = ax[names[2]]
            for i, (column, _) in enumerate(parts):
                for j, model in enumerate(MODELS):
                    layer = 0 if model == "conventional" else 12
                    values = split[(split.model == model) & (split.layer == layer)][column]
                    _points(c, values, i + (j - 1) * 0.25, model, width=0.05)
            c.axhline(0, color=GRAY, lw=0.8, ls="--")
            _categorical(c, [label for _, label in parts] if names == "def" else [""] * 3)
            c.tick_params(axis="x", length=0)
            if names == "abc":
                c.set_title("Parts at layer 12")
        _legend(ax["a"], [
            _handle("pretrained"),
            _handle("random"),
            _handle("conventional", ls=""),
            Line2D([], [], color=GRAY, ls=":", marker="x", label="Time-shifted pairs"),
        ], "upper left")  # fmt: skip
    return fig


def additional_decoding(main, by_source, differences, cross_main) -> Figure:
    """Figure S1: macro F1, each random seed, paired differences and the two transfer directions
    (1 s, layer 12). ``main``: subject, model, train, test, macro_f1; ``by_source``: subject,
    source, model, train, test, balanced_accuracy; ``differences``: subject, modality, comparison,
    difference; ``cross_main``: subject, model, train, test, variant, balanced_accuracy."""
    seeds = [("source", "pretrained", "pretrained", 1.0), ("source", "random0", "random", 1.0),
             ("source", "random1", "random", 0.7), ("source", "random2", "random", 0.45),
             ("source", "conventional", "conventional", 1.0)]  # fmt: skip
    with plt.style.context(STYLE):
        fig, ax = _mosaic([["a", "b", "b"], ["c", "c", "d"]], (7.2, 5.0))
        ax["b"].sharey(ax["a"])
        _models(ax["a"], main, "macro_f1", [("model", m, m, 1.0) for m in MODELS])
        ax["a"].set(ylabel="Macro F1", ylim=(0.29, 0.8), title="Macro F1")
        _models(ax["b"], by_source, "balanced_accuracy", seeds)
        ax["b"].set(ylabel=ACCURACY, title="Random seeds 0, 1 and 2 separately")
        comparisons = ["pretrained - random", "pretrained - conventional"]
        for i, comparison in enumerate(comparisons):
            for j, modality in enumerate(["eeg", "meg"]):
                d = differences[(differences.comparison == comparison)
                                & (differences.modality == modality)]  # fmt: skip
                _points(ax["c"], d.difference, i + (j - 0.5) * 0.3, color=DARK,
                        marker=MODALITY_MARKERS[modality], width=0.06)  # fmt: skip
        ax["c"].axhline(0, color=GRAY, lw=0.8, ls="--")
        _categorical(ax["c"], [c.replace(" - ", " − ").capitalize() for c in comparisons])
        ax["c"].set(ylabel=f"Paired difference,\n{ACCURACY.lower()}", title="Paired differences")
        _legend(ax["c"], [Line2D([], [], color=DARK, marker=MODALITY_MARKERS[m], ls="",
                                 label=m.upper()) for m in ("eeg", "meg")], "upper right")  # fmt: skip
        sel = cross_main[(cross_main.model == "pretrained") & (cross_main.train != cross_main.test)]
        color = COLORS["pretrained"]
        for variant, marker in (("raw", "o"), ("aligned", "x")):
            w = sel[sel.variant == variant].pivot(index="subject", columns="train",
                                                  values="balanced_accuracy")  # fmt: skip
            style = (
                {"facecolors": "none", "edgecolors": color} if marker == "o" else {"color": color}
            )
            ax["d"].scatter(w.eeg, w.meg, s=12, marker=marker, lw=0.7, zorder=3,
                            label="Label-free aligned" if variant == "aligned" else "Raw", **style)  # fmt: skip
        low, high = 0.25, 0.43
        ax["d"].plot([low, high], [low, high], color=GRAY, lw=0.7, ls=":")
        ax["d"].axhline(CHANCE, color=GRAY, ls="--", lw=0.8)
        ax["d"].axvline(CHANCE, color=GRAY, ls="--", lw=0.8)
        ax["d"].set(xlim=(low, high), ylim=(low, high), aspect="equal", xlabel="EEG → MEG",
                    ylabel="MEG → EEG", title="Pretrained UBM, per subject")  # fmt: skip
        _legend(ax["d"], loc="upper left", handletextpad=0.2)
        _legend(ax["b"], [_handle(m, ls="") for m in MODELS] + [_chance_handle()], "upper left",
                ncol=2)  # fmt: skip
    return fig


def validation(held, behaviour, leakage) -> Figure:
    """Figure S2: run-held-out decoding, behaviour-only decoders and leakage from outside the
    window. ``held``: subject, model, train, test, variant, balanced_accuracy (whole runs held
    out); ``behaviour``: subject, reference, balanced_accuracy; ``leakage``: subject, model,
    modality, duration, balanced_accuracy for the next stimulus's category, model
    "current_category" being its reference."""
    with plt.style.context(STYLE):
        fig, ax = _mosaic([["a", "a", "a"], ["b", "c", "c"]], (7.2, 5.0))
        _transfer(ax["a"], held[held.model.isin(UBM)])
        ax["a"].set_title("Whole runs held out")
        for i, (reference, (color, _, marker)) in enumerate(BEHAVIOUR.items()):
            values = behaviour[behaviour.reference == reference].balanced_accuracy
            _points(ax["b"], values, i, color=color, marker=marker, width=0.1)
        _chance(ax["b"])
        _categorical(ax["b"], [r.capitalize().replace("time ", "time\n") for r in BEHAVIOUR])
        ax["b"].set(ylabel=ACCURACY, title="Behaviour only", ylim=(0.29, 0.46))
        groups = [(m, d) for m in MODELS for d in (0.5, 1.0)]
        for i, (model, duration) in enumerate(groups):
            for j, modality in enumerate(["eeg", "meg"]):
                part = leakage[(leakage.model == model) & (leakage.duration == duration)
                               & (leakage.modality == modality)]  # fmt: skip
                _points(ax["c"], part.balanced_accuracy, i + (j - 0.5) * 0.3, model, width=0.05,
                        marker=MODALITY_MARKERS[modality])  # fmt: skip
        current = leakage[leakage.model == "current_category"].balanced_accuracy
        _reference(ax["c"], current, DARK, ":")
        _chance(ax["c"])
        _categorical(ax["c"], [f"{d:g} s" for _, d in groups])
        for i, model in enumerate(MODELS):
            ax["c"].text(2 * i + 0.5, -0.17, model.capitalize(), transform=ax["c"].get_xaxis_transform(),
                         ha="center", va="top")  # fmt: skip
        ax["c"].set(ylabel=f"{ACCURACY},\nnext stimulus's category", ylim=(0.26, 0.43),
                    title="Leakage from the next stimulus")  # fmt: skip
        _legend(ax["c"], [
            *[Line2D([], [], marker=MODALITY_MARKERS[m], color=DARK, ls="", label=m.upper())
              for m in ("eeg", "meg")],
            Line2D([], [], color=DARK, ls=":", label="From the current category only"),
        ], "upper left", ncol=3)  # fmt: skip
        _legend(ax["a"], [_handle(m, ls="") for m in UBM] + [_chance_handle()], "upper right")
    return fig


def _paired(ax, wide, xs, sources):
    """Paired subject values (one grey line per subject) at positions ``xs``; ``sources``: (column
    of ``wide``, model, alpha) per position."""
    for _, row in wide.iterrows():
        ax.plot(xs, row[[col for col, _, _ in sources]].to_numpy(), color=GRAY, lw=0.25,
                alpha=0.5, zorder=1)  # fmt: skip
    for x, (col, model, alpha) in zip(xs, sources, strict=True):
        _points(ax, wide[col], x, model, width=0.08, color=to_rgba(COLORS[model], alpha))


def _group_labels(ax, labels, positions):
    ax.set_xticks(positions, labels)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)


def report_generalization(main, channels) -> Figure:
    """Report figure 1 (1-s window, layer 12). ``main``: subject, model, train, test, variant,
    balanced_accuracy; ``channels``: subject, model, readout, layer, train, balanced_accuracy."""
    faded = 0.4
    with plt.style.context(STYLE):
        fig, ax = _mosaic([["a", "b", "c"]], (7.0, 2.25), width_ratios=[6.5, 9, 9])
        ax["c"].sharey(ax["a"])
        _models(ax["a"], main[main.variant == "raw"], "balanced_accuracy",
                [("model", m, m, 1.0) for m in MODELS])  # fmt: skip
        ax["a"].set(ylabel=ACCURACY, ylim=(0.29, 0.8), title="Within modality")

        directions = [("eeg", "meg"), ("meg", "eeg")]
        for i, (train, test) in enumerate(directions):
            sel = main[(main.train == train) & (main.test == test)]
            for j, model in enumerate(UBM):
                wide = sel[sel.model == model].pivot(index="subject", columns="variant",
                                                     values="balanced_accuracy")  # fmt: skip
                xs = 5 * i + 2 * j + np.array([0, 1])
                _paired(ax["b"], wide, xs, [("raw", model, 1.0), ("aligned", model, faded)])
        ax["b"].axvline(4, color="black", lw=0.5)
        _chance(ax["b"])
        _group_labels(ax["b"], [pair_label(*d) for d in directions], [1.5, 6.5])
        ax["b"].set(xlim=(-0.6, 8.6), ylim=(0.24, 0.47), title="Across modalities")

        for i, modality in enumerate(["eeg", "meg"]):
            sel = channels[channels.train == modality]
            for j, model in enumerate(UBM):
                wide = sel[sel.model == model].pivot(index="subject", columns="readout",
                                                     values="balanced_accuracy")  # fmt: skip
                xs = 5 * i + 2 * j + np.array([0, 1])
                _paired(ax["c"], wide, xs, [("mean", model, faded), ("channels", model, 1.0)])
        ax["c"].axvline(4, color="black", lw=0.5)
        _chance(ax["c"])
        _group_labels(ax["c"], ["EEG", "MEG"], [1.5, 6.5])
        ax["c"].set(xlim=(-0.6, 8.6), title="Mean-pooled vs channel-wise")
        ax["c"].tick_params(labelleft=False)

        _legend(ax["a"], [_handle(m, m.capitalize(), ls="") for m in MODELS], "upper left")
        _legend(ax["b"], [
            Line2D([], [], color=DARK, marker="o", ls="", label="Raw transfer"),
            Line2D([], [], color=DARK, marker="o", ls="", alpha=faded, label="Label-free aligned"),
            _chance_handle(),
        ], "upper right")  # fmt: skip
        _legend(ax["c"], [
            Line2D([], [], color=DARK, marker="o", ls="", alpha=faded, label="Mean over channels"),
            Line2D([], [], color=DARK, marker="o", ls="", label="Channels kept"),
        ], "upper left")  # fmt: skip
    return fig


def report_alignment(rsa, correlations, relation) -> Figure:
    """Report figure 2 (layer 12; conventional features at layer 0). ``rsa``: subject, model,
    control, rho, rho_matched, rho_shifted; ``correlations``: subject, model, pairing, r
    (Spearman over layers); ``relation``: model, rsa, decoding, mean_r, ci_low, ci_high
    (Fisher-z averages)."""
    controls = [("same_trial", "Same trial"), ("cross_presentation", "Other presentation")]
    faded = 0.4
    with plt.style.context(STYLE):
        fig, ax = _mosaic([["a", "b", "c"]], (7.0, 2.25), width_ratios=[6.5, 7.5, 10])
        for i, (control, _) in enumerate(controls):
            for j, model in enumerate(MODELS):
                values = rsa[(rsa.control == control) & (rsa.model == model)].rho
                _points(ax["a"], values, 4 * i + j, model, width=0.12)
        ax["a"].axhline(0, color="black", lw=0.5)
        ax["a"].axvline(3, color="black", lw=0.5)
        _group_labels(ax["a"], [title for _, title in controls], [1, 5])
        ax["a"].set(xlim=(-0.6, 6.6), ylabel="EEG–MEG RDM correlation (ρ)",
                    title="EEG–MEG RSA")  # fmt: skip

        cross = rsa[rsa.control == "cross_presentation"]
        for j, model in enumerate(MODELS):
            wide = cross[cross.model == model].set_index("subject")
            xs = 3 * j + np.array([0, 1])
            _paired(ax["b"], wide, xs, [("rho_matched", model, 1.0), ("rho_shifted", model, faded)])
        ax["b"].axhline(0, color="black", lw=0.5)
        _group_labels(ax["b"], [m.capitalize() for m in MODELS], [0.5, 3.5, 6.5])
        ax["b"].set(xlim=(-0.6, 7.6), ylabel="ρ, other presentation",
                    title="Time-shifted control")  # fmt: skip

        pairings = [("rsa_same", "within_decoding", "Same trial\n× within"),
                    ("rsa_same", "cross_decoding", "Same trial\n× across"),
                    ("rsa_cross", "within_decoding", "Other pres.\n× within"),
                    ("rsa_cross", "cross_decoding", "Other pres.\n× across")]  # fmt: skip
        names = {"rsa_same": "same-trial", "rsa_cross": "other-presentation",
                 "within_decoding": "within", "cross_decoding": "cross"}  # fmt: skip
        for i, (x, y, _) in enumerate(pairings):
            pairing = f"{names[x]} RSA\n× {names[y]}-modality"
            for j, model in enumerate(UBM):
                values = correlations[(correlations.pairing == pairing)
                                      & (correlations.model == model)].r  # fmt: skip
                row = relation[(relation.model == model) & (relation.rsa == x)
                               & (relation.decoding == y)].iloc[0]  # fmt: skip
                summary = pd.Series({"mean": row.mean_r, "ci_low": row.ci_low,
                                     "ci_high": row.ci_high})  # fmt: skip
                _points(ax["c"], values, i + (j - 0.5) * 0.32, model, width=0.06, summary=summary)
        ax["c"].axhline(0, color="black", lw=0.5)
        _group_labels(ax["c"], [label for *_, label in pairings], range(4))
        ax["c"].set(xlim=(-0.6, 3.6), ylim=(-1.05, 1.05), ylabel="Spearman r across layers",
                    title="RSA vs decoding across layers")  # fmt: skip

        _legend(ax["b"], [
            *[_handle(m, m.capitalize(), ls="") for m in MODELS],
            Line2D([], [], color=DARK, marker="o", ls="", label="Matched"),
            Line2D([], [], color=DARK, marker="o", ls="", alpha=faded, label="Time-shifted"),
        ], "upper right")  # fmt: skip
    return fig


CKA_CONTROLS = [
    ("same_trial", "Same trial"),
    ("cross_presentation", "Other presentation"),
    ("within_category", "Other presentation, within category"),
]


def rsa_decoding(layers_, correlations, axes_=None) -> Figure:
    """Matching-layer EEG/MEG similarity against cross-modality decoding across layers.
    ``layers_``: subject, model, layer, cross_decoding and the similarity columns of ``axes_``
    ((column, label) pairs, RSA by default); ``correlations``: subject, model, pairing, r
    (within-subject Spearman correlation over layers)."""
    axes_ = axes_ or [("rsa_same", "RSA, same trial (ρ)"),
                      ("rsa_cross", "RSA, other presentation (ρ)")]  # fmt: skip
    with plt.style.context(STYLE):
        fig, ax = _mosaic([["a", "b", "c"]], (7.2, 2.6), width_ratios=[1, 1, 1.2])
        for name, (x, xlabel) in zip("ab", axes_, strict=True):
            for model in UBM:
                m = layers_[layers_.model == model].groupby("layer")[[x, "cross_decoding"]].mean()
                ax[name].plot(m[x], m.cross_decoding, ls=LINES[model], marker=MARKERS[model],
                              color=COLORS[model], ms=3.5)  # fmt: skip
                for layer in (0, 6, 12):
                    ax[name].annotate(str(layer), (m[x][layer], m.cross_decoding[layer]),
                                      fontsize=6, xytext=(3, 3), textcoords="offset points")  # fmt: skip
            _chance(ax[name])
            ax[name].set(xlabel=xlabel)
        ax["a"].set_ylabel("Cross-modality decoding\n(aligned, mean of directions)")
        _legend(ax["a"], [*map(_handle, UBM), _chance_handle()], "lower right")
        pairings = list(dict.fromkeys(correlations.pairing))
        for i, pairing in enumerate(pairings):
            for j, model in enumerate(UBM):
                part = correlations[
                    (correlations.pairing == pairing) & (correlations.model == model)
                ]
                _points(ax["c"], part.r, i + (j - 0.5) * 0.3, model, width=0.06)
        ax["c"].axhline(0, color=GRAY, ls="--", lw=0.8)
        _categorical(ax["c"], pairings, fontsize=6, rotation=30, ha="right")
        ax["c"].set(ylabel="Spearman r over layers", ylim=(-1.05, 1.05))
    return fig


def cka(diagonal, matrices) -> Figure:
    """EEG/MEG debiased CKA. ``diagonal``: subject, model, control, layer, cka (matching layers;
    conventional at layer 0); ``matrices``: model, control, eeg_layer, meg_layer, cka (mean over
    subjects)."""
    with plt.style.context(STYLE):
        fig, ax = _mosaic("abc;def;ghi", (7.2, 7.2), width_ratios=[1.4, 1, 1])
        for (line, grid_name, diff_name), (control, title) in zip(
            ("abc", "def", "ghi"), CKA_CONTROLS, strict=True
        ):
            sel = diagonal[diagonal.control == control]
            for model in UBM:
                _band(ax[line], sel[sel.model == model], "layer", "cka", model)
            _points(ax[line], sel[sel.model == "conventional"].cka, 14.5, "conventional",
                    width=0.15)  # fmt: skip
            ax[line].axhline(0, color="black", lw=0.5)
            ax[line].set_xticks(LAYER_TICKS + [14.5], [*map(str, LAYER_TICKS), "Conv."])
            ax[line].set(title=title, xlabel="Layer", ylabel="EEG–MEG debiased CKA",
                         xlim=(-0.8, 15.3))  # fmt: skip
            grids = {m: matrices[(matrices.model == m) & (matrices.control == control)]
                     .pivot(index="eeg_layer", columns="meg_layer", values="cka").to_numpy()
                     for m in UBM}  # fmt: skip
            grid, diff = grids["pretrained"], grids["pretrained"] - grids["random"]
            signed = grid.min() < 0
            bound = np.abs(grid).max()
            image = ax[grid_name].imshow(grid, origin="lower",
                                         cmap="RdBu_r" if signed else "viridis",
                                         vmin=-bound if signed else 0, vmax=bound)  # fmt: skip
            fig.colorbar(image, ax=ax[grid_name], shrink=0.75, label="CKA")
            bound = np.abs(diff).max()
            image = ax[diff_name].imshow(diff, origin="lower", cmap="RdBu_r", vmin=-bound,
                                         vmax=bound)  # fmt: skip
            fig.colorbar(image, ax=ax[diff_name], shrink=0.75, label="ΔCKA")
            for name, panel_title in ((grid_name, "Pretrained UBM"),
                                      (diff_name, "Pretrained − random")):  # fmt: skip
                ax[name].set(title=panel_title, xlabel="MEG layer", ylabel="EEG layer",
                             xticks=[0, 6, 12], yticks=[0, 6, 12])  # fmt: skip
                ax[name].grid(False)
        _legend(ax["a"], [*map(_handle, UBM), _handle("conventional", ls="")], "upper left")
    return fig


def cka_pooling(pooling) -> Figure:
    """EEG/MEG debiased CKA of the channel-kept read-out against the average over channels and
    time patches. ``pooling``: subject, model, pooling, control, layer, cka."""
    with plt.style.context(STYLE):
        fig, ax = _mosaic([["a", "b", "c"]], (7.2, 2.6), sharey=True)
        for name, (control, title) in zip("abc", CKA_CONTROLS, strict=True):
            sel = pooling[pooling.control == control]
            for model in UBM:
                part = sel[sel.model == model]
                _band(ax[name], part[part.pooling == "mean"], "layer", "cka", model)
                _band(ax[name], part[part.pooling == "channels"], "layer", "cka", model, ls=":",
                      marker="x", color=to_rgba(COLORS[model], 0.6))  # fmt: skip
            ax[name].axhline(0, color="black", lw=0.5)
            ax[name].set(title=title, xlabel="Layer", xticks=sorted(pooling.layer.unique()))
        ax["a"].set_ylabel("EEG–MEG debiased CKA")
        _legend(ax["a"], [
            *(_handle(m, f"{LABELS[m]}, averaged") for m in UBM),
            *(_handle(m, f"{LABELS[m]}, channels kept", ls=":", marker="x",
                      color=to_rgba(COLORS[m], 0.6)) for m in UBM),
        ], "upper left")  # fmt: skip
    return fig


def render_all(cfg) -> dict[str, Figure]:
    """Draw every figure from the saved summary tables and save it."""
    from ubm_cross_modal.config import resolve_path
    from ubm_cross_modal.experiments import collect

    A = cfg.analysis
    layer, duration = A.main_layer, A.main_duration
    summary = resolve_path(A.output).parent / "summary"

    def csv(name):
        return pd.read_csv(summary / f"{name}.csv")

    scores = csv("subject_scores")
    at_main = (scores.layer == layer) | (scores.model == "conventional")
    main = scores[(scores.duration == duration) & at_main]
    layered = scores[(scores.duration == duration) & scores.model.isin(UBM)]
    durations = scores[(scores.train == scores.test) & at_main]
    explo = csv("stats_exploratory")
    exp3 = explo[explo.family == "exp3_pretrained_vs_random"]
    pattern = r"(?P<train>\w+)->(?P<test>\w+) (?P<variant>\w+) L(?P<layer>\d+)"
    layer_tests = exp3.test.str.extract(pattern).astype({"layer": int})
    layer_tests["p_holm"] = exp3.p_holm.to_numpy()
    sources = pd.read_parquet(summary / "decoding_scores.parquet")
    by_source = sources[(sources.duration == duration) & (sources.train == sources.test)
                        & ((sources.layer == layer) | (sources.model == "conventional"))]  # fmt: skip
    subjects = [f"{int(s):02d}" for s in sorted(scores.subject.unique())]
    soa = collect(cfg, "trials", subjects).next_onset.min()
    held = csv("subject_run_heldout")
    behaviour = csv("subject_behaviour")
    rsa = csv("subject_rsa")

    figures = {
        "fig1_within_modality": within(
            main, layered, layer_tests, csv("subject_confusion"), csv("subject_channels")
        ),  # fmt: skip
        "fig2_cross_modality": cross(main[main.model.isin(UBM)], layered),
        "fig3_temporal_controls": temporal(
            durations, csv("subject_window_neighbors"), soa, csv("subject_motor"), behaviour
        ),  # fmt: skip
        "fig4_representational_geometry": geometry(rsa, csv("summary_exp7_cross_layer")),
        "fig5_rsa_components": rsa_components(
            csv("subject_rsa_parts"), csv("subject_rsa_decoding_r")
        ),  # fmt: skip
        "fig6_rsa_cka": rsa_cka(
            rsa, csv("subject_rsa_parts"), csv("subject_cka_time"), csv("subject_cka_parts")
        ),
        "figS1_additional_decoding": additional_decoding(
            main, by_source, csv("subject_differences_exp4"), main
        ),  # fmt: skip
        "figS2_validation_controls": validation(
            held[(held.layer == layer) | (held.model == "conventional")],
            behaviour,
            csv("subject_next_stimulus"),
        ),  # fmt: skip
    }
    channels = csv("subject_channels")
    channels = channels[channels.layer == layer].groupby(
        ["subject", "model", "readout", "train"], as_index=False).balanced_accuracy.mean()  # fmt: skip
    main_rsa = rsa[(rsa.layer == layer) | (rsa.model == "conventional")]
    report = {
        "fig1_functional_generalization": report_generalization(main, channels),
        "fig2_representational_alignment": report_alignment(
            main_rsa, csv("subject_rsa_decoding_r"), csv("stats_rsa_decoding")
        ),  # fmt: skip
    }
    for folder, group in ((A.figures_final, figures), (A.figures_report, report)):
        for name, fig in group.items():
            save(fig, resolve_path(folder), name)
    return figures | report


if __name__ == "__main__":
    from ubm_cross_modal.config import load_config

    render_all(load_config())
