# Technical Notes
#### mikael.mieskolainen@cern.ch (2026)

LaTeX sources and figures for the TWISTGRAPH technical notes:

- `pi0gamma/twistgraph_pi0gamma.tex`: ALLEGRO barrel ECAL single-$\gamma$ vs $\pi^0$ tagging
- `toptag/twistgraph_toptag.tex`: hadronic top tagging on the Top Quark Tagging Benchmark Dataset

## Requirements

- TeX Live with `pdflatex`, `bibtex` and `latexmk`
- Python 3 with `numpy` and `matplotlib` (only needed to regenerate figures)
- `pdftoppm` (only needed to refresh cover PNG thumbnails in `misc/`)

## Recompile PDFs

From the repository root:

```sh
make -C tex/pi0gamma
make -C tex/toptag
```

Each `Makefile` compiles into its local `build/` directory with `latexmk` and copies the resulting PDF to `tex/pi0gamma/twistgraph_pi0gamma.pdf` and `tex/toptag/twistgraph_toptag.pdf`. The front-page draft date updates automatically at compile time.

To force a full rebuild when file contents are unchanged (for example to refresh the compile date):

```sh
latexmk -g -pdf -interaction=nonstopmode -halt-on-error -outdir=build -cd tex/pi0gamma/twistgraph_pi0gamma.tex
cp tex/pi0gamma/build/twistgraph_pi0gamma.pdf tex/pi0gamma/twistgraph_pi0gamma.pdf

latexmk -g -pdf -interaction=nonstopmode -halt-on-error -outdir=build -cd tex/toptag/twistgraph_toptag.tex
cp tex/toptag/build/twistgraph_toptag.pdf tex/toptag/twistgraph_toptag.pdf
```

To check the build logs for warnings or overfull boxes:

```sh
grep -n "Warning\|Overfull" tex/pi0gamma/build/twistgraph_pi0gamma.log tex/toptag/build/twistgraph_toptag.log
```

## Regenerate Figures

Pre-rendered vector PDFs are stored under `tex/pi0gamma/figures/` and `tex/toptag/figures/`. To regenerate them from saved run outputs under `runs/`:

```sh
python3 tex/pi0gamma/plot_roc_by_energy.py
python3 tex/pi0gamma/plot_feature_histograms.py 1
python3 tex/toptag/plot_roc_by_mass_and_multiplicity.py
```

For `pi0gamma`, run `plot_feature_histograms.py` with block starts `1, 101, 201, ..., 1901` to render all 20 histogram blocks.

## Refresh Cover Thumbnails for README

```sh
pdftoppm -png -r 150 -f 1 -l 1 -singlefile tex/pi0gamma/twistgraph_pi0gamma.pdf misc/twistgraph_pi0gamma_cover
pdftoppm -png -r 150 -f 1 -l 1 -singlefile tex/toptag/twistgraph_toptag.pdf misc/twistgraph_toptag_cover
```
