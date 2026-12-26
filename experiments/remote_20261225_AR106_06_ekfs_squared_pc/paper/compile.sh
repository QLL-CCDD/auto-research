#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

# 1. Regenerate all 4 vector figures directly from frozen results/fig_data & results/*.json
python3 -X utf8 make_figures.py

# 2. Clean stale aux files
rm -f main.aux main.bbl main.blg main.log main.out main.pdf

# 3. Sandboxed LaTeX + BibTeX compilation (3 post-bibtex passes to settle all cross-refs)
pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex
pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex
pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex

# 4. Render every page at 150 DPI for visual inspection (G26)
rm -rf build_pages
mkdir -p build_pages
pdftoppm -png -r 150 main.pdf build_pages/page

# 5. Print PDF metadata, page count & warning summary
pdfinfo main.pdf | grep -E "^Title:|^Pages:|^Page size:"
echo "=== Undefined refs/cites/rerun ==="
grep -E "Citation.*undefined|Reference.*undefined|LaTeX Warning:.*multiply defined|Label\(s\) may have changed" main.log || echo "NONE (0)"
echo "=== Overfull hboxes ==="
grep -E "Overfull \\\\hbox" main.log || echo "NONE (0)"
echo "=== Overfull vboxes ==="
grep -E "Overfull \\\\vbox" main.log || echo "NONE (0)"
