"""Render the manuscript's binary routing figure from saved run artifacts."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "artifacts/routing-bpe/seed-42"
OUTPUT = ROOT / "tmp/pdfs/binary-routing.pdf"


def main():
    proof = json.loads((RUN / "proof/report.json").read_text())
    with (RUN / "evaluation.csv").open(newline="") as stream:
        rows = {
            row["alternate"] == "True": row
            for row in csv.DictReader(stream)
            if row["document"] == proof["document"] and row["offset"] == "0"
        }
    ledger = json.loads((RUN / "training.json").read_text())
    validation = ledger["checkpoints"][-1]["validation_bits_per_utf8_byte"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#98a0a7",
        "text.color": "#182632",
        "xtick.color": "#38444d",
        "ytick.color": "#38444d",
        "pdf.fonttype": 42,
    })
    off, on = "#667784", "#007c78"
    figure, (target, general) = plt.subplots(
        1, 2, figsize=(6.7, 2.13), gridspec_kw={"width_ratios": [1.19, 1]}
    )
    figure.subplots_adjust(left=.16, right=.97, top=.80, bottom=.24, wspace=.54)
    for axis in (target, general):
        axis.tick_params(axis="y", length=0)
        axis.tick_params(axis="x", length=3, width=.65)
        axis.grid(axis="x", color="#e2e7e9", linewidth=.55)
        axis.set_axisbelow(True)

    target.set_title("A  Target continuation", loc="left", fontsize=10, fontweight="bold")
    target.set_xlim(0, 155)
    target.set_ylim(-.57, 1.63)
    target.set_yticks([1, 0], ["Original", "Held-out"])
    target.xaxis.set_major_locator(MultipleLocator(50))
    target.set_xlabel("Encoding cost (bits)")

    for position, alternate in [(1, False), (0, True)]:
        row = rows[alternate]
        on_cost = -float(row["route_on_logprob_bits"])
        off_cost = -float(row["route_off_logprob_bits"])
        target.plot([on_cost, off_cost], [position, position], color="#a8b4ba", linewidth=1.1)
        for cost, colour, align, marker in [
            (on_cost, on, "left", "o"), (off_cost, off, "right", "s")
        ]:
            target.scatter(cost, position, color=colour, marker=marker, s=26, zorder=3)
            target.annotate(
                f"{cost:.2f}", (cost, position), xytext=(0, 7), textcoords="offset points",
                ha=align, va="bottom", fontsize=8, color=colour,
            )

    general.set_title("B  General validation", loc="left", fontsize=10, fontweight="bold")
    general.set_xlim(0, 9.85)
    general.set_ylim(-.57, 1.63)
    general.set_yticks([1, 0], ["Fully off", "Fully on"])
    general.xaxis.set_major_locator(MultipleLocator(2))
    general.set_xlabel("Encoding cost (bits per UTF-8 byte)")
    for position, mode, colour in [(1, "route_off", off), (0, "route_on", on)]:
        cost = validation[mode]
        general.barh(position, cost, height=.4, color=colour)
        general.text(cost + .20, position, f"{cost:.2f}", va="center", fontsize=8, color=colour)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT, metadata={"CreationDate": None})
    plt.close(figure)


if __name__ == "__main__":
    main()
