# =============================================================================
# TethysPath manuscript and figure build
#
#   make              build TethysPath.pdf
#   make figures      regenerate dashboards and figures from a saved checkpoint
#   make pdf          build TethysPath.pdf
#   make html         build a standalone HTML version
#   make docx         build a Word version
#   make epub         build an EPUB version
#   make test         run the Julia test suite
#   make instantiate  instantiate the Julia project environment
#   make run          run the full TethysPath pipeline into OUTPUT_DIR
#   make view         open the PDF
#   make clean        remove LaTeX and pandoc intermediates
#
# Requirements: Julia (for figures, tests, and runs), pandoc, and a LaTeX
# installation providing lualatex (for the PDF target). Figure generation needs
# the input datasets under inputs/.
# =============================================================================

PAPER       = TethysPath
MD          = $(PAPER).md
PDF         = $(PAPER).pdf
HTML        = $(PAPER).html
DOCX        = $(PAPER).docx
EPUB        = $(PAPER).epub
BIB         = references.bib
FIGDIR      = media
PROJECT    ?= .
FIG_PROJECT ?= $(PROJECT)
CONFIG     ?= configs/snowcrab.toml
OUTPUT_DIR ?= $(FIGDIR)

PANDOC     ?= pandoc
PDFENGINE  ?= lualatex
JULIA      ?= julia

PANDOC_COMMON = --from=markdown+tex_math_dollars+tex_math_single_backslash --citeproc --bibliography=$(BIB)
PANDOC_PDF    = $(PANDOC_COMMON) --standalone --pdf-engine=$(PDFENGINE)
PANDOC_HTML   = $(PANDOC_COMMON) --standalone --to=html5 --mathjax --embed-resources

.PHONY: all figures pdf html docx epub test instantiate run view clean

all: pdf

# ---- Figures and documents --------------------------------------------------

# Re-render dashboards, figures and summaries from the full results checkpoint
# in OUTPUT_DIR. Run `make run` first if that checkpoint does not exist yet.
figures:
	$(JULIA) --project=$(FIG_PROJECT) TethysPathRun.jl --config=$(CONFIG) --figures-only=true --output-dir=$(OUTPUT_DIR)

pdf: $(PDF)
html: $(HTML)
docx: $(DOCX)
epub: $(EPUB)

$(PDF): $(MD) $(BIB)
	$(PANDOC) $(MD) $(PANDOC_PDF) --output=$(PDF)

$(HTML): $(MD) $(BIB)
	$(PANDOC) $(MD) $(PANDOC_HTML) --output=$(HTML)

$(DOCX): $(MD) $(BIB)
	$(PANDOC) $(MD) $(PANDOC_COMMON) --to=docx --output=$(DOCX)

$(EPUB): $(MD) $(BIB)
	$(PANDOC) $(MD) $(PANDOC_COMMON) --to=epub --toc --output=$(EPUB)

# ---- Environment and tests --------------------------------------------------

instantiate:
	$(JULIA) --project=$(PROJECT) -e "using Pkg; Pkg.instantiate()"

test:
	$(JULIA) --project=$(PROJECT) -e "using Pkg; Pkg.test()"

# ---- Pipeline runs ----------------------------------------------------------

# Full pipeline. Writes the Zarr checkpoints, CSV tables, TOML summaries and
# dashboards into OUTPUT_DIR (media/ by default).
run:
	$(JULIA) --project=$(FIG_PROJECT) TethysPathRun.jl --config=$(CONFIG) --output-dir=$(OUTPUT_DIR)

# ---- Utilities --------------------------------------------------------------

ifeq ($(OS),Windows_NT)
view: $(PDF)
	powershell -NoProfile -Command "Start-Process '$(PDF)'"

clean:
	powershell -NoProfile -Command "Remove-Item -Force -ErrorAction SilentlyContinue *.aux, *.bbl, *.bcf, *.blg, *.log, *.out, *.run.xml, *.spl, *.toc, *.lof, *.lot, *.fls, *.fdb_latexmk"
else
view: $(PDF)
	xdg-open $(PDF)

clean:
	rm -f *.aux *.bbl *.bcf *.blg *.log *.out *.run.xml *.spl *.toc *.lof *.lot *.fls *.fdb_latexmk
endif
