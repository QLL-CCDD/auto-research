#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
rm -f main.aux main.bbl main.blg main.log main.out main.toc main.fls main.fdb_latexmk
pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape main.tex
pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape main.tex
pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape main.tex
echo "=== Compilation complete ==="
pdfinfo main.pdf | grep -E "Pages|File size" || true
echo "=== Overfull hbox & rerun check ==="
grep -E "Overfull \\\\hbox|Undefined control|Citation .* undefined|Reference .* undefined|Label\\(s\\) may have changed" main.log || echo "0 warnings/errors"
