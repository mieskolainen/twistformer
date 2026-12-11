# Photon identification ROC curves at fixed generated energy
#
# mikael.mieskolainen@cern.ch (2026)

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D


ENERGIES = (5, 10, 20, 35, 50, 80, 100)
MODELS = (("TWISTGRAPH", "#205996", "-"), ("Transformer", "#ae501e", "--"))


def energy_bins(evaluation):
    """
    Read the test sample bins for generated particle energy

    Args:
        evaluation: Directory of a saved test evaluation
    Returns:
        bins: True energy bins in ascending order
    """
    categories = json.loads((evaluation / "categories.json").read_text())["categories"]
    return next(item["bins"] for item in categories if item["observable"] == "truth_energy")


def plot_comparison(evaluations, output, *, class_index=1):
    """
    Plot true-energy test ROC curves for the selected signal class

    Args:
        evaluations: Test evaluation directories for TWISTGRAPH and the Transformer
        output:      Vector PDF file for the report
        class_index: Signal class index, 1 for photon selection or 0 for pion selection
    """
    if class_index == 1:
        class_name = "gamma"
        xlabel = r"Pion efficiency  $\epsilon_{\pi^0\to\gamma\gamma}$"
        ylabel = r"Photon efficiency  $\epsilon_\gamma$"
        title = "ROC curves by particle energy (photon selection)"
    elif class_index == 0:
        class_name = "pi0"
        xlabel = r"Photon efficiency  $\epsilon_\gamma$"
        ylabel = r"Pion efficiency  $\epsilon_{\pi^0\to\gamma\gamma}$"
        title = "ROC curves by particle energy (pion selection)"
    else:
        raise ValueError(f"Unsupported class_index: {class_index}")

    prefix = f"class_{class_index}_"
    figure = Figure(figsize=(7.04, 8.5))
    axes = figure.subplots(4, 2).ravel()
    figure.subplots_adjust(left=.11, right=.975, bottom=.069, top=.924, wspace=.26, hspace=.55)
    bins_by_model = [energy_bins(directory) for directory in evaluations]
    auc_rows = []
    for axis, energy, bins in zip(axes[:-1], ENERGIES, zip(*bins_by_model, strict=True), strict=True):
        axis.set_title(f"{energy} GeV", loc="left", fontsize=11, fontweight="normal", pad=4)
        axis.set_xscale("log")
        axis.set_xlim(1e-4, 1)
        axis.set_ylim(-.015, 1.025)
        axis.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 1], [r"$10^{-4}$", r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$", "1"])
        axis.set_yticks([0, .25, .5, .75, 1], ["0", "0.25", "0.50", "0.75", "1"])
        axis.tick_params(labelsize=8, length=3)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(True, color="#d9dfe3", linewidth=.5)
        row = [str(energy)]
        for directory, info, (_, color, style) in zip(evaluations, bins, MODELS, strict=True):
            assert info["low"] <= energy < info["high"]
            assert (info["low"], info["high"], info["support"]["events"]) == (
                bins[0]["low"], bins[0]["high"], bins[0]["support"]["events"]
            )
            selection = directory / info["directory"]
            schema = json.loads((selection / "schema.json").read_text())
            metrics = json.loads((selection / "metrics.json").read_text())
            assert schema["outputs"] == ["pi0", "gamma"] and schema["signal_class"] == 1
            assert np.isclose(metrics["roc_bootstrap"]["confidence_level"], .68268949)
            with np.load(selection / "curves.npz") as curves:
                fpr, tpr = curves[f"{prefix}fpr"], curves[f"{prefix}tpr"]
                area = np.sum(np.diff(fpr) * (tpr[:-1] + tpr[1:]) / 2)
                assert np.isclose(area, metrics["classes"][class_name]["auc"])
                row.append(f"{area:.4f}")
                axis.fill_between(curves[f"{prefix}band_fpr"], curves[f"{prefix}tpr_lower"],
                                  curves[f"{prefix}tpr_upper"], color=color, alpha=.12, linewidth=0)
                axis.plot(fpr, tpr, color=color, linestyle=style, linewidth=1.35, zorder=3)
        auc_rows.append(row)

    handles = [Line2D([], [], color=color, linestyle=style, linewidth=1.8, label=label)
               for label, color, style in MODELS]
    figure.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=10,
                  handlelength=3.2, columnspacing=3)
    figure.supxlabel(xlabel, fontsize=10, y=.012)
    figure.supylabel(ylabel, fontsize=10, x=.007)
    summary = axes[-1]
    summary.set_axis_off()
    summary.set_title("Area under the ROC curve", loc="left", fontsize=11, fontweight="normal", pad=4)
    table = summary.table(cellText=auc_rows, colLabels=[r"$E$ [GeV]", *(name for name, _, _ in MODELS)],
                          cellLoc="right", colLoc="right", colWidths=[.19, .39, .42],
                          bbox=(0, -.08, 1, 1.0), edges="open")
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    for index in range(3):
        cell = table[0, index]
        cell.visible_edges = "B"
        cell.set_edgecolor("#8294a4")
        cell.get_text().set_weight("normal")
    figure.savefig(output, metadata={"Title": title,
                                     "CreationDate": None, "ModDate": None})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot the saved true-energy test ROC curves")
    parser.add_argument("twistgraph_evaluation", type=Path)
    parser.add_argument("transformer_evaluation", type=Path)
    args = parser.parse_args()
    figures_dir = Path(__file__).resolve().parent / "figures"
    with mpl.rc_context({"pdf.fonttype": 42, "path.simplify": False, "font.family": "DejaVu Sans"}):
        plot_comparison((args.twistgraph_evaluation, args.transformer_evaluation),
                        figures_dir / "roc_by_true_energy.pdf", class_index=1)
        plot_comparison((args.twistgraph_evaluation, args.transformer_evaluation),
                        figures_dir / "roc_pi0_by_true_energy.pdf", class_index=0)
