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
#   make gh-pages     publish the dashboard to the gh-pages branch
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
CONFIG          ?= configs/snowcrab.toml
OUTPUT_DIR      ?= $(FIGDIR)
DASH_DIR        ?= ../lakehouse/TethysPath
DASH_HTML        = movement_dashboard.html
DASH_DATA        = movement_dashboard.data.zz
GH_PAGES_REMOTE ?= origin
GH_PAGES_DIR    ?= .gh-pages
PAGES_BRANCH    ?= gh-pages

PANDOC     ?= pandoc
PDFENGINE  ?= lualatex
JULIA      ?= julia

PANDOC_COMMON = --from=markdown+tex_math_dollars+tex_math_single_backslash --citeproc --bibliography=$(BIB)
PANDOC_PDF    = $(PANDOC_COMMON) --standalone --pdf-engine=$(PDFENGINE) --syntax-highlighting=none
PANDOC_HTML   = $(PANDOC_COMMON) --standalone --to=html5 --mathjax --embed-resources

.PHONY: all figures pdf html docx epub test instantiate run gh-pages view clean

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

# ---- Dashboard publication --------------------------------------------------
# Publishes movement_dashboard.html (as index.html), its .data.zz sidecar, and
# .nojekyll to gh-pages using a temporary git worktree so the main working tree
# never leaves its current branch.

ifeq ($(OS),Windows_NT)
gh-pages:
	powershell -NoProfile -Command "$$ErrorActionPreference = 'Stop'; if (-not (Test-Path -LiteralPath '$(DASH_DIR)/$(DASH_HTML)')) { throw 'Missing $(DASH_DIR)/$(DASH_HTML); run make run or make figures first.' }; if (-not (Test-Path -LiteralPath '$(DASH_DIR)/$(DASH_DATA)')) { throw 'Missing $(DASH_DIR)/$(DASH_DATA); run make run or make figures first.' }; git ls-remote --exit-code --heads '$(GH_PAGES_REMOTE)' '$(PAGES_BRANCH)' *> $$null; $$rc = $$LASTEXITCODE; if ($$rc -ne 0 -and $$rc -ne 2) { throw ('git ls-remote failed with exit code ' + $$rc) }; if (Test-Path '$(GH_PAGES_DIR)') { Remove-Item -Recurse -Force '$(GH_PAGES_DIR)' }; git worktree prune; if ($$rc -eq 0) { git fetch '$(GH_PAGES_REMOTE)' '$(PAGES_BRANCH)'; if ($$LASTEXITCODE -ne 0) { exit $$LASTEXITCODE }; git worktree add --force --detach '$(GH_PAGES_DIR)' '$(GH_PAGES_REMOTE)/$(PAGES_BRANCH)' } else { git show-ref --verify --quiet 'refs/heads/$(PAGES_BRANCH)'; if ($$LASTEXITCODE -eq 0) { git worktree add --force '$(GH_PAGES_DIR)' '$(PAGES_BRANCH)' } else { Write-Host 'Creating orphan $(PAGES_BRANCH) branch'; git worktree add --force --orphan -b '$(PAGES_BRANCH)' '$(GH_PAGES_DIR)' } }; if ($$LASTEXITCODE -ne 0) { exit $$LASTEXITCODE }; Copy-Item -Force -LiteralPath '$(DASH_DIR)/$(DASH_HTML)' -Destination '$(GH_PAGES_DIR)/index.html'; Copy-Item -Force -LiteralPath '$(DASH_DIR)/$(DASH_DATA)' -Destination '$(GH_PAGES_DIR)/$(DASH_DATA)'; if (-not (Test-Path '$(GH_PAGES_DIR)/.nojekyll')) { New-Item -ItemType File -Path '$(GH_PAGES_DIR)/.nojekyll' | Out-Null }; Push-Location '$(GH_PAGES_DIR)'; git add 'index.html' '$(DASH_DATA)' '.nojekyll'; git diff --cached --quiet; if ($$LASTEXITCODE -ne 0) { git commit -m 'Publish snow crab movement connectivity dashboard'; if ($$LASTEXITCODE -ne 0) { Pop-Location; exit $$LASTEXITCODE } }; git push '$(GH_PAGES_REMOTE)' 'HEAD:$(PAGES_BRANCH)'; $$pushRc = $$LASTEXITCODE; Pop-Location; git worktree remove --force '$(GH_PAGES_DIR)'; exit $$pushRc"
else
gh-pages:
	@test -f '$(DASH_DIR)/$(DASH_HTML)' || { echo 'Missing $(DASH_DIR)/$(DASH_HTML); run make run or make figures first.' >&2; exit 1; }
	@test -f '$(DASH_DIR)/$(DASH_DATA)' || { echo 'Missing $(DASH_DIR)/$(DASH_DATA); run make run or make figures first.' >&2; exit 1; }
	@git ls-remote --exit-code --heads $(GH_PAGES_REMOTE) $(PAGES_BRANCH) >/dev/null 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then \
	  git fetch $(GH_PAGES_REMOTE) $(PAGES_BRANCH) || exit $$?; \
	  rm -rf $(GH_PAGES_DIR); git worktree prune; \
	  git worktree add --force --detach $(GH_PAGES_DIR) $(GH_PAGES_REMOTE)/$(PAGES_BRANCH) || exit $$?; \
	elif [ $$rc -eq 2 ]; then \
	  rm -rf $(GH_PAGES_DIR); git worktree prune; \
	  if git show-ref --verify --quiet refs/heads/$(PAGES_BRANCH); then \
	    git worktree add --force $(GH_PAGES_DIR) $(PAGES_BRANCH) || exit $$?; \
	  else \
	    echo "Creating orphan $(PAGES_BRANCH) branch"; \
	    git worktree add --force --orphan -b $(PAGES_BRANCH) $(GH_PAGES_DIR) || exit $$?; \
	  fi; \
	else \
	  echo "git ls-remote failed with exit code $$rc" >&2; exit $$rc; \
	fi
	@cp -f '$(DASH_DIR)/$(DASH_HTML)' '$(GH_PAGES_DIR)/index.html'
	@cp -f '$(DASH_DIR)/$(DASH_DATA)' '$(GH_PAGES_DIR)/$(DASH_DATA)'
	@touch '$(GH_PAGES_DIR)/.nojekyll'
	@cd $(GH_PAGES_DIR) && git add index.html $(DASH_DATA) .nojekyll && \
	  (git diff --cached --quiet || git commit -m "Publish snow crab movement connectivity dashboard") && \
	  git push $(GH_PAGES_REMOTE) HEAD:$(PAGES_BRANCH)
	@git worktree remove --force $(GH_PAGES_DIR)
endif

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
