"""Rebuild the README figures from the recorded checkpoint evaluations."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter


HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
BEFORE = "#41647d"
AFTER = "#a73142"
PARTIAL = "#1f746a"
CONTROL = "#565b62"


def updates_label(value, _position):
    if value >= 1_000_000:
        return f"{value / 1_000_000:g}M"
    if value >= 1000:
        return f"{value / 1000:g}k"
    return f"{value:g}"


def format_axis(axis):
    axis.grid(axis="y", color="#e5e8eb", linewidth=.7)
    axis.set_axisbelow(True)
    axis.xaxis.set_major_formatter(FuncFormatter(updates_label))
    axis.xaxis.set_minor_formatter(NullFormatter())


def series(axis, rows, x, y, *args, **kwargs):
    selected = [row for row in rows if row[x] is not None and row[y] is not None]
    return axis.plot([row[x] for row in selected], [row[y] for row in selected], *args, **kwargs)


def save(fig, name):
    for extension in ("png", "pdf"):
        fig.savefig(HERE / "figures" / f"{name}.{extension}", dpi=190)
    plt.close(fig)


def full_history(pre, post, bayes_reference):
    fig, axes = plt.subplots(2, 2, sharex="col", sharey="row", figsize=(8.8, 5.2),
                             gridspec_kw={"width_ratios": [1.50, 1]}, layout="constrained")
    (kl_before, kl_after), (r2_before, r2_after) = axes
    kl_before.set_title("Prediction only", loc="left", color=BEFORE)
    kl_after.set_title("Prediction + 0.1 probe penalty", loc="left", color=AFTER)
    switch, last = post[0]["total_updates"], post[-1]["total_updates"]
    for row_axes, metric in zip(axes, ("test_kl", "belief_r2")):
        left, right = row_axes
        series(left, pre, "total_updates", metric, color=BEFORE, lw=1.6,
               marker="." if metric == "belief_r2" else None, ms=3.0)
        series(right, post, "total_updates", metric, color=AFTER, lw=1.6)
        right.spines["left"].set_visible(False)
        right.tick_params(axis="y", which="both", left=False, labelleft=False)
        left.spines["right"].set_visible(True)
        left.spines["right"].set_color("#a3abb0")
        left.spines["right"].set_linestyle((0, (3, 3)))
        for axis in row_axes:
            format_axis(axis)
    kl_before.set(yscale="log", ylim=(5e-5, .23), ylabel="Test KL above Bayes (nats)")
    kl_before.yaxis.set_major_locator(LogLocator(base=10))
    r2_before.set(xscale="log", xlim=(.92, switch), ylim=(0, 1.025), ylabel=r"Held-out affine belief $R^2$")
    r2_before.xaxis.set_major_locator(FixedLocator([1, 10, 100, 1000, 10000, 100000]))
    r2_before.xaxis.set_major_formatter(FuncFormatter(updates_label))
    r2_after.set_xlim(switch, last * 1.006)
    r2_after.xaxis.set_major_locator(FixedLocator([1_000_000, 1_100_000, 1_200_000, 1_300_000]))
    r2_after.axhline(bayes_reference, color=CONTROL, linewidth=.9, linestyle="--")
    r2_after.annotate("Bayes bit + logit reference", (.04, bayes_reference),
                      xycoords=("axes fraction", "data"), xytext=(0, -6), textcoords="offset points",
                      va="top", fontsize=8, color=CONTROL)
    fig.supxlabel("Total optimizer updates (log scale before 1M, linear after)")
    save(fig, "learning_curves")


def probe_controls(post, bayes_reference):
    fig, (whole, partial) = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(8.8, 3.5),
                                       layout="constrained")
    positive = [row for row in post if row["penalty_updates"] > 0]
    series(whole, positive, "penalty_updates", "belief_r2", color=AFTER, lw=1.7, label="Shared affine probe")
    series(whole, positive, "penalty_updates", "bit_logit_r2", color=CONTROL, lw=1.3, label="Current bit + model logit")
    whole.axhline(bayes_reference, color=CONTROL, lw=.9, ls="--", label="Current bit + Bayes logit")
    series(partial, positive, "penalty_updates", "partial_r2", color=PARTIAL, marker=".", ms=3, lw=1.5)
    partial.axhline(post[0]["partial_r2"], color=CONTROL, lw=.9, ls=":")
    partial.annotate("At the warm start", (.98, post[0]["partial_r2"]),
                     xycoords=("axes fraction", "data"), xytext=(0, -6), textcoords="offset points",
                     ha="right", va="top", fontsize=8.5, color=CONTROL)
    whole.set(title="Whole belief", ylabel=r"Held-out affine belief $R^2$", xscale="log", ylim=(0, 1.025))
    partial.set(title="Beyond the current bit and model logit", ylabel=r"Held-out partial affine $R^2$")
    whole.xaxis.set_major_locator(FixedLocator([500, 1000, 3000, 10000, 30000, 100000, 300000]))
    for axis in (whole, partial):
        axis.set(xlabel="Updates with penalty")
        format_axis(axis)
    whole.legend(frameon=False, loc="upper right", fontsize=8.5)
    save(fig, "probe_controls")


def main():
    plt.rcParams.update({
        "font.size": 10,
        "axes.labelsize": 10.5,
        "axes.titlesize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#2a2a2a",
        "pdf.fonttype": 42,
    })
    with (DATA / "learning_curves.csv").open(newline="") as stream:
        rows = [{key: float(value) if value else None for key, value in row.items()}
                for row in csv.DictReader(stream)]
    pre = [row for row in rows if row["penalty_updates"] is None]
    post = [row for row in rows if row["penalty_updates"] is not None]
    if pre[-1]["test_kl"] != post[0]["test_kl"] or pre[-1]["belief_r2"] != post[0]["belief_r2"]:
        raise ValueError("The training phases must share their boundary checkpoint.")
    reference = json.loads((DATA / "provenance.json").read_text())["bayes_bit_logit_r2"]
    full_history(pre, post, reference)
    probe_controls(post, reference)


if __name__ == "__main__":
    main()
