# Training distributions at fixed ECAL gun energies
#
# mikael.mieskolainen@cern.ch (2026)

import argparse
import json
import re
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import LogFormatterMathtext, MaxNLocator, NullLocator, ScalarFormatter

parser = argparse.ArgumentParser(description="Render one block of ranked observables at the seven particle energies")
parser.add_argument("first_rank", type=int, help="First rank in a block of 100, starting at rank 1")
parser.add_argument("--rank", type=int, help="Render one rank from the block")
parser.add_argument("--output", type=Path, help="Write the figure to this PDF")
arguments = parser.parse_args()
directory = Path(__file__).resolve().parent
run = directory.parents[1] / "runs/new2"
ranking = json.loads((run / "checkpoints/best_feature_importance.json").read_text())
metadata = json.loads((run / "plots/training_distributions.json").read_text())
start = arguments.first_rank - 1
stop = min(start + 100, len(ranking["features"]))
if start < 0 or start % 100 or start >= stop:
    parser.error("first_rank must start a block in the saved ranking (1, 101, 201, ...)")
energies = [5, 10, 20, 35, 50, 80, 100]
group, = metadata["category_groups"]
assert group["observable"] == "truth_energy" and len(metadata["categories"]) == 8
assert np.array_equal(np.searchsorted(group["edges"], energies, side="right"), np.arange(1, 8))
assert np.array_equal(np.sum(metadata["events"][1:], axis=0), metadata["events"][0])
assert metadata["classes"] == ["pi0", "gamma"]
names = {name: index for index, name in enumerate(metadata["features"])}
with np.load(run / "plots/training_distributions.npz") as file:
    blocks = {key: file[key] for key in file.files}

mpl.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 7.2,
                     "axes.linewidth": .6, "axes.labelcolor": "#25394a", "xtick.color": "#334b59",
                     "ytick.color": "#334b59", "axes.edgecolor": "#899ba4", "lines.dash_capstyle": "butt"})
styles = [{"color": "#17638a", "ls": "-", "lw": .95},
          {"color": "#be542c", "ls": (0, (3.0, 1.6)), "lw": .95}]
reference_yields = blocks["weights_0"][0,1:].sum(-1)
rows = ranking["features"][start:stop]
if arguments.rank is not None:
    rows = [row for row in rows if row["rank"] == arguments.rank]
    if not rows or arguments.output is None:
        parser.error("--rank requires a rank in the selected block and a separate --output PDF")
with PdfPages(arguments.output or directory / "figures" / f"histograms_{start+1:04d}.pdf") as output:
    for row in rows:
        block, offset = divmod(names[row["feature"]], metadata["feature_block"])
        edges = blocks[f"edges_{block}"][offset]
        weights = blocks[f"weights_{block}"][offset]
        assert len(edges) == 49 and np.all(np.diff(edges) > 0) and weights.shape == (8, 2, 48)
        assert np.isfinite(weights).all() and np.all(weights >= 0)
        np.testing.assert_allclose(weights[0], weights[1:].sum(0), rtol=1e-10, atol=1e-7)
        np.testing.assert_allclose(weights[1:].sum(-1), reference_yields, rtol=1e-10, atol=1e-7)
        assert weights[1:][weights[1:] > 0].min() > .55 and weights[1:].max() < 10000
        peak_separation = re.fullmatch(r"shower_radial_profile_(theta|phi)_s[13]_distance_D\d+to\d+", row["feature"])
        figure = Figure(figsize=(7.1, 2.28))
        axes = figure.subplots(2, 4).flatten()
        figure.subplots_adjust(left=.086, right=.968, bottom=.19, top=.90, hspace=.78, wspace=.32)
        for axis, energy, counts in zip(axes[:7], energies, weights[1:], strict=True):
            axis.set_yscale("log")
            if peak_separation:
                # Each stored unit corresponds to 25 mrad in the projected profile
                boundaries = 25 * edges[::3]
                widths = np.diff(boundaries)
                for index, samples in enumerate(counts):
                    yields = samples.reshape(-1, 3).sum(axis=1)
                    present = yields > 0
                    centers = boundaries[:-1] + widths * (.28 if index == 0 else .72)
                    axis.bar(centers[present], yields[present] - .55, width=.40 * widths[present], bottom=.55,
                             color=styles[index]["color"], linewidth=0)
                axis.set_xlim(0, max(160, boundaries[-1]))
                axis.set_xticks([0, 40, 80, 120, 160])
            else:
                for samples, style in zip(counts, styles, strict=True):
                    axis.stairs(samples, edges, baseline=None, **style)
                axis.set_xlim(edges[0], edges[-1])
                axis.xaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=2))
            axis.set_ylim(.55, 1.e4)
            axis.set_yticks([1, 100, 10000])
            axis.yaxis.set_major_formatter(LogFormatterMathtext())
            axis.yaxis.set_minor_locator(NullLocator())
            formatter = ScalarFormatter(useMathText=True, useOffset=False)
            formatter.set_powerlimits((-3, 4))
            axis.xaxis.set_major_formatter(formatter)
            axis.grid(axis="y", color="#dce3e7", lw=.5)
            axis.tick_params(length=2.5, width=.5, pad=2.3)
            axis.set_axisbelow(True)
            axis.spines[["top", "right"]].set_visible(False)
            axis.set_title(f"{energy} GeV", loc="left", pad=2.5, color="#213d4d",
                           fontweight="normal", fontsize=8.6)
        figure.text(.013, .55, "Weighted events / bin", rotation=90, ha="center",
                    va="center", fontsize=8, color="#25394a")
        xlabel = "Peak separation [mrad]  (25 mrad × observable value)" if peak_separation else "Observable value"
        figure.text(.514, .015, xlabel, ha="center", fontsize=8, color="#25394a")
        legend = axes[7]
        legend.axis("off")
        handles = ([Patch(color=style["color"]) for style in styles] if peak_separation
                   else [Line2D([], [], **style) for style in styles])
        legend.legend(handles,
                      [r"$\pi^0\to\gamma\gamma$", r"Single $\gamma$"],
                      loc="center left", frameon=False, borderaxespad=0, handlelength=2.7,
                      fontsize=8.2, labelcolor="#25394a", labelspacing=.6)
        output.savefig(figure)
        figure.clear()
print(f"Completed ranks {start+1} to {stop}", flush=True)
