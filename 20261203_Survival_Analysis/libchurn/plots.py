"""Lifecycle figures from stored engine results, separate from model computation."""
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np

_MODEL_STYLES = {
    "cox_ph": {"label": "Cox PH", "color": "#3B6E9B", "linestyle": "-"},
    "weibull_aft": {"label": "Weibull AFT", "color": "#8A64A3", "linestyle": "--"},
}



def plot_cohort_lifecycles(cohort_results):
    """Return cohort figures using the probability scheme stored in each result.

    Results must share the same partition scheme for comparable colors/cutoffs.
    Figures display precomputed predictions and phases, not observed KM fits.
    """
    partitions, labels = _common_partitions(cohort_results)
    colors = _phase_colors(labels)
    maximum_probability = _common_probability_limit(cohort_results, partitions)
    return {
        name: _plot_cohort(name, results, partitions, colors, maximum_probability)
        for name, results in cohort_results.items()
    }


def _common_partitions(cohorts):
    results = [result for models in cohorts.values() for result in models.values()]
    if not results:
        raise ValueError("Provide at least one cohort lifecycle result.")
    partitions = results[0].details["partitions"]
    if any(result.details["partitions"] != partitions for result in results):
        raise ValueError("Lifecycle figures require a common partition scheme.")

    return partitions, results[0].details["partition_labels"]


def _phase_colors(labels):
    positions = np.linspace(0.1, 0.9, len(labels))
    palette = plt.get_cmap("RdYlGn_r")
    return {label: palette(position) for label, position in zip(labels, positions)}


def _common_probability_limit(cohorts, partitions):
    maxima = [result.summary["conditional_churn_probability"].max()
              for results in cohorts.values() for result in results.values()]
    visible_cutoffs = [cutoff for cutoff in partitions.values() if cutoff < 1]
    return min(1.02, max([0.01, *visible_cutoffs, *maxima]) * 1.15)


def _plot_cohort(name, results, partitions, colors, maximum_probability):
    figure = plt.figure(figsize=(12, 6.4), layout="constrained")
    grid = figure.add_gridspec(2, 2, height_ratios=[3, 1])
    survival_ax = figure.add_subplot(grid[0, 0])
    probability_ax = figure.add_subplot(grid[0, 1], sharex=survival_ax)
    stage_ax = figure.add_subplot(grid[1, :], sharex=survival_ax)

    _plot_survival(survival_ax, results)
    _plot_probability(probability_ax, results, partitions, colors, maximum_probability)
    _plot_stage_tracks(stage_ax, results, colors)
    _label_figure(figure, name, results)

    return figure


def _plot_survival(ax, results):
    for strategy, result in results.items():
        curve = result.details["population_survival"]
        ax.plot(curve.index, curve, linewidth=2, **_MODEL_STYLES[strategy])

    ax.set(title="Model-predicted cohort survival", ylabel="Survival probability", ylim=(0, 1.02))
    ax.grid(alpha=0.2)
    ax.legend(loc="lower left", frameon=False)


def _plot_probability(ax, results, partitions, colors, maximum_probability):
    for strategy, result in results.items():
        summary = result.summary
        boundaries = np.r_[summary["start_month"], summary["end_month"].iloc[-1]]
        probabilities = summary["conditional_churn_probability"].to_numpy()
        ax.stairs(probabilities, boundaries, baseline=None, linewidth=1.8, **_MODEL_STYLES[strategy])
        _mark_peaks(ax, result.details["peaks"], _MODEL_STYLES[strategy]["color"])

    _plot_probability_cutoffs(ax, partitions, colors)
    ax.set(title="Lifecycle churn probability", ylabel="Conditional churn per grid interval",
           ylim=(0, maximum_probability))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(alpha=0.2)
    ax.legend(loc="upper right", frameon=False, fontsize=8)


def _mark_peaks(ax, peaks, color):
    ax.scatter(peaks["peak_tenure"], peaks["conditional_churn_probability"],
               marker="^", s=35, color=color, zorder=4)


def _plot_probability_cutoffs(ax, partitions, colors):
    for name, cutoff in partitions.items():
        if cutoff < 1:
            ax.axhline(cutoff, color=colors[name], linestyle=":", linewidth=1,
                       label=f"{name} ≤ {cutoff:.1%}")


def _plot_stage_tracks(ax, results, colors):
    strategies = list(results)
    for track, strategy in enumerate(reversed(strategies)):
        _draw_stage_track(ax, track + 0.5, results[strategy].summary, colors)

    first = next(iter(results.values())).summary
    labels = [_MODEL_STYLES[strategy]["label"] for strategy in reversed(strategies)]
    ax.set(yticks=np.arange(len(strategies)) + 0.5, yticklabels=labels,
           ylim=(0, len(strategies)), xlim=(first["start_month"].iloc[0], first["end_month"].iloc[-1]),
           xlabel="Months since signup", title="Lifecycle phases")
    ax.legend(handles=_stage_legend(colors), loc="upper center", bbox_to_anchor=(0.5, -0.65),
              ncol=4, frameon=False, fontsize=9)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)


def _draw_stage_track(ax, position, summary, phase_colors):
    starts = summary["start_month"].to_numpy()
    widths = (summary["end_month"] - summary["start_month"]).to_numpy()
    colors = summary["stage"].map(phase_colors).tolist()
    ax.barh(position, widths, left=starts, height=0.65, color=colors)

def _stage_legend(colors):
    return [Patch(facecolor=color, label=stage) for stage, color in colors.items()]


def _label_figure(figure, name, results):
    first = next(iter(results.values()))
    count = len(first.details["profile_weights"])
    figure.suptitle(f"{name} · {count:,} source profiles", fontsize=15)
    figure.supxlabel(
        "Phases use user-defined upper probability bounds; triangles mark sampled local probability peaks.\n"
        "These are fitted profile-mixture predictions, not observed cohort rates; tenure is measured from signup.",
        fontsize=9,
    )
