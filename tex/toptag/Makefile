# Build the hadronic top-tagging feature ranking
#
# mikael.mieskolainen@cern.ch (2026)

REPORT := twistgraph_toptag
SOURCES := $(wildcard sections/*.tex)
FIGURES := $(wildcard figures/*.pdf)

.PHONY: all
all: $(REPORT).pdf

$(REPORT).pdf: $(REPORT).tex $(SOURCES) $(FIGURES) references.bib Makefile
	latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build $<
	cp build/$@ $@
