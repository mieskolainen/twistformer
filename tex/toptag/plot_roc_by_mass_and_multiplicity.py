# Hadronic top-tagging ROC curves by jet mass and constituent multiplicity
#
# mikael.mieskolainen@cern.ch (2026)

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D


BOOTSTRAP_RESAMPLES = 100
BOOTSTRAP_CONFIDENCE = 0.6826894921370859
BOOTSTRAP_SEED = 101

MASS_BINS = (
    (0.0, 120.0, r"$m_J < 120$ GeV"),
    (120.0, 150.0, r"$120 \leq m_J < 150$ GeV"),
    (150.0, 200.0, r"$150 \leq m_J < 200$ GeV"),
    (200.0, np.inf, r"$m_J \geq 200$ GeV"),
)

MULTIPLICITY_BINS = (
    (0.0, 40.0, r"$N_{\mathrm{const}} < 40$"),
    (40.0, 60.0, r"$40 \leq N_{\mathrm{const}} < 60$"),
    (60.0, 80.0, r"$60 \leq N_{\mathrm{const}} < 80$"),
    (80.0, np.inf, r"$N_{\mathrm{const}} \geq 80$"),
)


def binary_roc(targets, scores):
    """
    Compute the binary ROC curve and area under the curve

    Args:
        targets: Binary class labels with 1 as signal
        scores:  Signal probabilities or decision scores
    Returns:
        result:  Dictionary with fpr, tpr, auc and rejection at 50% signal efficiency
    """
    order = np.argsort(-scores, kind="mergesort")
    sorted_targets = targets[order]
    sorted_scores = scores[order]
    # Keep only the final index of each distinct score value
    distinct = np.r_[np.flatnonzero(np.diff(sorted_scores)), sorted_scores.size - 1]
    tp = np.cumsum(sorted_targets == 1)[distinct]
    fp = np.cumsum(sorted_targets == 0)[distinct]
    tpr = np.r_[0.0, tp / tp[-1]]
    fpr = np.r_[0.0, fp / fp[-1]]
    area = float(np.trapz(tpr, fpr))
    fpr_at_50 = float(np.interp(0.5, tpr, fpr))
    rejection_50 = float(1.0 / fpr_at_50) if fpr_at_50 > 0.0 else float(np.inf)
    # Resample curve onto a compact log-linear grid for fast vector rendering
    plot_fpr = np.unique(np.r_[0.0, np.geomspace(1e-5, 1.0, 600), np.linspace(0.0, 1.0, 400)])
    plot_tpr = np.interp(plot_fpr, fpr, tpr)
    return {"fpr": plot_fpr, "tpr": plot_tpr, "auc": area, "rejection_50": rejection_50}


def bootstrap_roc_band(targets, scores, *, n_resamples, confidence, seed):
    """
    Estimate central pointwise bootstrap intervals on signal efficiency at fixed background efficiency

    Args:
        targets:     Binary class labels with 1 as signal
        scores:      Signal probabilities or decision scores
        n_resamples: Number of bootstrap replicas
        confidence:  Central percentile coverage
        seed:        Random seed for NumPy Generator
    Returns:
        result:      Dictionary with band_fpr, tpr_lower and tpr_upper
    """
    order = np.argsort(-scores, kind="mergesort")
    sorted_targets = (targets[order] == 1)
    sorted_scores = scores[order]
    distinct = np.r_[np.flatnonzero(np.diff(sorted_scores)), sorted_scores.size - 1]
    fpr_grid = np.unique(np.r_[0.0, np.geomspace(1e-5, 1.0, 201), np.linspace(0.0, 1.0, 201)])

    generator = np.random.default_rng(seed)
    n_events = sorted_targets.size
    replicas = np.empty((n_resamples, fpr_grid.size), dtype=float)
    for index in range(n_resamples):
        counts = generator.multinomial(n_events, np.full(n_events, 1.0 / n_events))
        tp = np.cumsum(counts * sorted_targets)[distinct]
        fp = np.cumsum(counts * (~sorted_targets))[distinct]
        tpr = np.r_[0.0, tp / tp[-1]]
        fpr = np.r_[0.0, fp / fp[-1]]
        replicas[index] = np.interp(fpr_grid, fpr, tpr)

    alpha = 0.5 * (1.0 - confidence)
    lower, upper = np.quantile(replicas, [alpha, 1.0 - alpha], axis=0)
    return {"band_fpr": fpr_grid, "tpr_lower": lower, "tpr_upper": upper}


def format_rejection(value):
    """
    Format QCD rejection compactly for panel annotations

    Args:
        value: Rejection factor at 50% top efficiency
    Returns:
        text:  Compact formatted label
    """
    if value >= 1000:
        return f"{value:,.0f}".replace(",", "{,}")
    if value >= 100:
        return f"{value:.0f}"
    return f"{value:.1f}"


def plot_roc(evaluation, output):
    """
    Plot two-row test ROC curves sliced by jet mass and constituent multiplicity

    Args:
        evaluation: Directory of a saved top-tagging test evaluation
        output:     Vector PDF file for the report
    """
    with np.load(evaluation / "predictions.npz") as predictions:
        targets = predictions["targets"].astype(np.int64)
        scores = predictions["probabilities"][:, 1].astype(np.float64)
        jet_mass = predictions["observable_jet_mass"].astype(np.float64)
        n_constituents = predictions["observable_n_constituents"].astype(np.float64)

    with np.load(evaluation / "curves.npz") as inclusive_curves:
        raw_fpr = inclusive_curves["class_1_fpr"]
        raw_tpr = inclusive_curves["class_1_tpr"]
    inclusive_fpr = np.unique(np.r_[0.0, np.geomspace(1e-5, 1.0, 600), np.linspace(0.0, 1.0, 400)])
    inclusive_tpr = np.interp(inclusive_fpr, raw_fpr, raw_tpr)
    inclusive_auc = json.loads((evaluation / "metrics.json").read_text())["classes"]["top"]["auc"]

    rows = (
        ("Jet mass", jet_mass, MASS_BINS),
        ("Constituent multiplicity", n_constituents, MULTIPLICITY_BINS),
    )

    figure = Figure(figsize=(9.2, 5.25))
    axes = figure.subplots(2, 4, sharex=True, sharey=True)
    figure.subplots_adjust(left=0.072, right=0.988, bottom=0.095, top=0.875, wspace=0.15, hspace=0.30)

    seed_offset = 0
    for row_index, (row_label, observable, bins) in enumerate(rows):
        total_in_row = 0
        for col_index, (low, high, title) in enumerate(bins):
            axis = axes[row_index, col_index]
            mask = (observable >= low) & (observable < high)
            count = int(np.count_nonzero(mask))
            total_in_row += count
            result = binary_roc(targets[mask], scores[mask])
            band = bootstrap_roc_band(
                targets[mask],
                scores[mask],
                n_resamples=BOOTSTRAP_RESAMPLES,
                confidence=BOOTSTRAP_CONFIDENCE,
                seed=BOOTSTRAP_SEED + seed_offset,
            )
            seed_offset += 1

            axis.set_xscale("log")
            axis.set_xlim(1e-4, 1.0)
            axis.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 1.0], [r"$10^{-4}$", r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$", "1"])
            axis.set_ylim(0.0, 1.02)
            axis.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.50", "0.75", "1"])

            axis.plot(inclusive_fpr, inclusive_tpr, color="#7a8d9c", linestyle="--", linewidth=1.05, zorder=2)
            axis.fill_between(band["band_fpr"], band["tpr_lower"], band["tpr_upper"], color="#a3cbed", alpha=0.85, linewidth=0, zorder=3)
            axis.plot(result["fpr"], result["tpr"], color="#185798", linewidth=1.45, zorder=4)

            axis.set_title(title, fontsize=10.5, color="#192f40", pad=4)
            annotation = (
                f"AUC {result['auc']:.4f}\n"
                f"$R_{{50}} = {format_rejection(result['rejection_50'])}$\n"
                f"{count:,} jets"
            )
            axis.text(
                0.96,
                0.05,
                annotation,
                ha="right",
                va="bottom",
                transform=axis.transAxes,
                fontsize=7.9,
                color="#1b3040",
                linespacing=1.18,
                bbox={"facecolor": "white", "alpha": 0.82, "edgecolor": "none", "pad": 1.2},
            )
            axis.grid(color="#cfd9e2", alpha=0.75, linewidth=0.5)
            axis.spines[["top", "right"]].set_visible(False)
            axis.tick_params(labelsize=8.5, length=3)

            if row_index == 1:
                axis.set_xlabel(r"QCD efficiency $\epsilon_{\mathrm{QCD}}$", fontsize=9.5)
            if col_index == 0:
                axis.set_ylabel(r"Top efficiency $\epsilon_t$", fontsize=9.5)

        if total_in_row != targets.size:
            raise ValueError(f"{row_label} bins cover {total_in_row} of {targets.size} test jets")

    handles = [
        Line2D([], [], color="#185798", linewidth=1.6, label="Selected interval (68% bootstrap band)"),
        Line2D([], [], color="#7a8d9c", linestyle="--", linewidth=1.15, label=f"Inclusive test sample (AUC {inclusive_auc:.4f})"),
    ]
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.535, 0.99), ncol=2, frameon=False, fontsize=9.8, handlelength=2.8, columnspacing=2.4)
    figure.savefig(
        output,
        metadata={
            "Title": "Hadronic top-tagging ROC curves by jet mass and constituent multiplicity",
            "CreationDate": None,
            "ModDate": None,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot saved test ROC curves by jet mass and constituent multiplicity")
    parser.add_argument("evaluation", type=Path)
    args = parser.parse_args()
    with mpl.rc_context({"pdf.fonttype": 42, "path.simplify": False, "font.family": "DejaVu Sans"}):
        plot_roc(
            args.evaluation,
            Path(__file__).resolve().parent / "figures/roc_by_mass_and_multiplicity.pdf",
        )
