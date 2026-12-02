"""Generate plots from recorded runs and an explicitly verified certificate."""

from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .certification import parse_rational


def log2_fraction(value):
    return math.log2(value.numerator) - math.log2(value.denominator)


def plot_run(run: Path, out: Path, verified_certificate: Path):
    with (run / "evaluation.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    cert = json.loads(verified_certificate.read_text())
    selected = [row for row in rows if row["kind"] == "target" and row["alternate"] == "False"
                and int(row["prefix_offset"]) == cert["prefix_offset"]]
    groups = defaultdict(list)
    for row in selected:
        if row["final"] == "True":
            groups[int(row["exposures"])].append(row)
    levels = sorted(groups)
    x = {level: i for i, level in enumerate(levels)}
    out.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 1, figsize=(7.5, 7.0), sharex=True, layout="constrained")
    for condition, label, colour in (("baseline", "Matched baseline", "#385984"),
                                     ("skyline", "Skyline", "#b4552b")):
        key = f"{condition}_logprob_bits"
        averages = [mean(float(row[key]) for row in groups[r]) for r in levels]
        axes[0].plot(range(len(levels)), averages, "o-", color=colour, label=f"{label}, mean")
        for r, observations in groups.items():
            axes[0].scatter([x[r]] * len(observations), [float(row[key]) for row in observations],
                            color=colour, alpha=.40, s=18)
    selected_final = next(row for row in selected
                          if row["final"] == "True" and row["document_id"] == cert["document_id"])
    sky_lower = log2_fraction(parse_rational(cert["skyline"]["continuation_probability_lower"]))
    axes[0].scatter(x[int(selected_final["exposures"])], sky_lower, marker="v", color="#247653",
                    s=55, label=f"Skyline lower bound, {cert['document_id']}", zorder=5)
    for family, label, colour in (("random_string", "Random strings", "#714c90"),
                                  ("association", "Colour associations", "#1d7775")):
        for i, r in enumerate(levels):
            gains = [float(row["gain_bits"]) for row in groups[r] if row["family"] == family]
            axes[1].scatter([i] * len(gains), gains, s=22, color=colour, alpha=.7,
                            label=label if i == 0 else None)
    axes[1].plot(range(len(levels)), [mean(float(row["gain_bits"]) for row in groups[r]) for r in levels],
                 color="#252a35", linewidth=1.4, label="Mean across families")
    axes[1].axhline(0, color="#aaa", linewidth=.9)
    axes[0].set_ylabel("Continuation log-likelihood (bits)")
    axes[1].set_ylabel("Skyline − baseline (bits)")
    axes[1].set_xticks(range(len(levels)), levels)
    axes[1].set_xlabel("Full-document training exposures")
    axes[0].set_title("Target likelihood and learning gain by exposure")
    for ax in axes:
        ax.legend(loc="best", fontsize=8)
        ax.grid(axis="y", alpha=.17)
        ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(out / "gain-by-exposure.png", dpi=180)
    plt.close(fig)

    observations = sorted([row for row in selected if row["document_id"] == cert["document_id"]],
                          key=lambda row: int(row["skyline_step"]))
    fig, ax = plt.subplots(figsize=(7, 3.75), layout="constrained")
    ax.plot([int(row["skyline_step"]) for row in observations],
            [float(row["gain_bits"]) for row in observations], "o-", color="#385984", label="Measured gain")
    ax.scatter(int(selected_final["skyline_step"]), cert["certified_learning_gain_bits"],
               marker="v", s=58, color="#247653", zorder=5, label="Lean lower bound")
    ax.axhline(0, color="#aaa", linewidth=.9)
    ax.grid(axis="y", alpha=.17)
    ax.spines[["right", "top"]].set_visible(False)
    ax.set_xlabel("Optimizer step")
    ax.set_ylabel("Learning gain (bits)")
    ax.set_title(f"Checkpoint learning gain for {cert['document_id']}")
    ax.legend(loc="best")
    fig.savefig(out / "gain-by-step.png", dpi=180)
    plt.close(fig)


def plot_ensemble(report_path: Path, path: Path):
    report = json.loads(report_path.read_text())
    members = report["members"]
    seeds = [str(member["seed"]) for member in members]
    measured = [member["measured_gain_bits"] for member in members]
    certified = [member["certified_lower_bound_bits"] for member in members]
    mean_bound = float(parse_rational(report["certified_mean_gain_lower_bound_bits"]))
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.axhline(0, color="#aaa", linewidth=.9)
    ax.vlines(range(len(seeds)), certified, measured, color="#909baa", linewidth=1.4)
    ax.scatter(seeds, measured, color="#385984", label="Measured gain", zorder=3)
    ax.scatter(seeds, certified, marker="v", color="#247653", s=50,
               label="Lean lower bound", zorder=3)
    ax.axhline(mean_bound, color="#247653", linewidth=1, linestyle="--", alpha=.7,
               label="Mean lower bound")
    ax.set_xlabel("Training seed")
    ax.set_ylabel("Learning gain (bits)")
    ax.set_title(f"Matched-pair learning gain for {report['document_id']}")
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(loc="lower right")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_wording_pilot(report, path: Path):
    conditions = (("random_string", "Random code"), ("association", "Colour fact"))
    words = {"original": ("Training wording", "#385984"), "held_out": ("Held-out wording", "#b4552b")}
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(8.4, 4.6), layout="constrained")
    for ax, (family, title) in zip(axes, conditions, strict=True):
        cells = [cell for cell in report["cells"] if cell["family"] == family]
        levels = sorted({cell["exposure"] for cell in cells})
        for cell in cells:
            label, color = words[cell["wording"]]
            x = levels.index(cell["exposure"]) + (-.13 if cell["wording"] == "original" else .13)
            observations = [member["measured_gain_bits"] for member in cell["members"]]
            offsets = [(i - (len(observations) - 1) / 2) * .012 for i in range(len(observations))]
            ax.scatter([x + offset for offset in offsets], observations, s=18, alpha=.4, color=color)
            ax.scatter(x, cell["measured_mean_gain_bits"], s=43, color=color, zorder=3,
                       label=label if cell["exposure"] == levels[0] else None)
            ax.scatter(x, float(parse_rational(cell["mean_lower_bound_bits"])), marker="v",
                       edgecolor="#247653", facecolor="white", linewidth=1.3, s=55, zorder=4,
                       label="Lean mean lower bound" if cell["exposure"] == levels[0]
                       and cell["wording"] == "original" else None)
        ax.set_xticks(range(len(levels)), levels)
        ax.set_xlabel("Training exposures")
        ax.set_title(title)
        ax.axhline(0, color="#888", linewidth=.8)
        ax.grid(axis="y", alpha=.17)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Skyline learning gain (bits)")
    axes[1].legend(loc="upper left", fontsize=8)
    fig.suptitle("Counterfactual gain under changed wording across eight matched pairs")
    fig.savefig(path, dpi=180)
    plt.close(fig)
