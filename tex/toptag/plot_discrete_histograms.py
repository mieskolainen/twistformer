# Training distributions of integer jet observables at fixed jet energies
#
# mikael.mieskolainen@cern.ch (2026)

import argparse
from io import BytesIO
from pathlib import Path
from shutil import copyfile

import fitz
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import NullLocator


COLORS = ("#AE4822", "#17649C")


def plot_counts(yields, energy_edges, classes):
    """
    Plot class yields in integer bins with common axes across jet energies

    Args:
        yields:        Training jets by integer value, energy and class
        energy_edges:  Jet energy bin edges in GeV
        classes:       Class names in the stored order
    Returns:
        figure:  Vector histogram panels
    """
    maximum = len(yields) - 1
    if maximum <= 10:
        starts = np.arange(maximum + 1)
        xlabel = "Observable value (integer count)"
    else:
        starts = np.r_[0, 2 ** np.arange(maximum.bit_length())]
        xlabel = "Integer count (bins 0, 1, 2–3, 4–7, 8–15, …)"
    counts = np.add.reduceat(yields, starts, axis=0)
    decade = max(1, int(np.ceil(np.log10(counts.max()))))
    positions = np.arange(len(starts))
    # Reserve space for the longer labels at large multiplicity
    if maximum <= 10:
        ticks = positions
    else:
        tick_limit = 4 if starts[-1] >= 100 else 6
        ticks = np.linspace(0, positions[-1], min(tick_limit, len(starts))).round().astype(int)
    figure = Figure(figsize=(7.5, 115 / 72))
    axes = figure.subplots(1, len(energy_edges) - 1, sharey=True)
    figure.subplots_adjust(left=.078, right=.99, bottom=.32, top=.83, wspace=.13)
    for energy, axis in enumerate(axes):
        low, high = energy_edges[energy:energy + 2]
        title = f"{low:.0f}–{high:.0f} GeV" if np.isfinite(high) else f"≥{low:.0f} GeV"
        axis.set_title(title, fontsize=8.5, pad=3)
        axis.set_yscale("log")
        axis.set_ylim(.52, 1.12 * 10**decade)
        powers = np.unique([0, decade // 2, decade])
        axis.set_yticks(10 ** powers, ["1" if p == 0 else rf"$10^{{{p}}}$" for p in powers])
        axis.yaxis.set_minor_locator(NullLocator())
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#D6DEE3", linewidth=.5)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_linewidth(.55)
        for category, color in enumerate(COLORS):
            heights = counts[:, energy, category]
            shown = heights > 0
            centers = positions[shown] + (-.205 if category == 0 else .205)
            axis.bar(centers, heights[shown] - .52, width=.37, bottom=.52, color=color)
        margin = 1.3 if len(starts) <= 2 else .65
        right_margin = max(margin, 1.2) if starts[-1] >= 100 else margin
        axis.set_xlim(-margin, positions[-1] + right_margin)
        axis.set_xticks(ticks, [str(starts[tick]) for tick in ticks])
        axis.tick_params(labelsize=7.0, width=.45, length=2.0, pad=2)
    axes[0].set_ylabel("Jets per bin", fontsize=8)
    figure.text(.079, .065, xlabel, fontsize=8.3)
    figure.legend([Patch(color=color) for color in COLORS], classes, loc="lower right",
                  bbox_to_anchor=(.995, .005), ncol=2, frameon=False, fontsize=8.3,
                  handlelength=1.0, columnspacing=1.2)
    return figure


def render_block(first_rank, output):
    """
    Replace the discrete histogram pages in a catalogue block

    Args:
        first_rank:  First observable rank in the block
        output:      Destination PDF for the complete block
    """
    directory = Path(__file__).resolve().parent / "figures"
    source = directory / f"histograms_{first_rank:04d}.pdf"
    with np.load(directory / "discrete_training_counts.npz") as data:
        ranks, offsets, yields = data["ranks"], data["offsets"], data["yields"]
        energy_edges, classes = data["energy_edges"], data["classes"]
    indices = np.flatnonzero((ranks >= first_rank) & (ranks < first_rank + 100))
    if not len(indices):
        copyfile(source, output)
        return
    indices = indices[np.argsort(ranks[indices])]
    with BytesIO() as buffer, fitz.open(source) as original, fitz.open() as result:
        with PdfPages(buffer) as pages:
            for i in indices:
                figure = plot_counts(yields[offsets[i]:offsets[i + 1]], energy_edges, classes)
                pages.savefig(figure)
                figure.clear()
        with fitz.open(stream=buffer.getvalue(), filetype="pdf") as updated:
            next_page = 0
            for page, index in enumerate(indices):
                target = int(ranks[index]) - first_rank
                if next_page < target:
                    result.insert_pdf(original, from_page=next_page, to_page=target - 1, final=False)
                result.insert_pdf(updated, from_page=page, to_page=page, final=False)
                next_page = target + 1
            if next_page < len(original):
                result.insert_pdf(original, from_page=next_page, to_page=len(original) - 1)
            result.save(output, garbage=3, deflate=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render the integer observables in a ranked jet histogram block")
    parser.add_argument("first_rank", type=int)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    render_block(options.first_rank, options.output)
