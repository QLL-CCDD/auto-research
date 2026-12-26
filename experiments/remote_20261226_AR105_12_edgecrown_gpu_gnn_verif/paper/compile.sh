#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
rm -f main.aux main.bbl main.blg main.log main.out main.pdf
pdflatex -interaction=nonstopmode -halt-on-error main.tex > /tmp/ar105_12_pdflatex1.log 2>&1
bibtex main > /tmp/ar105_12_bibtex.log 2>&1
pdflatex -interaction=nonstopmode -halt-on-error main.tex > /tmp/ar105_12_pdflatex2.log 2>&1
pdflatex -interaction=nonstopmode -halt-on-error main.tex > /tmp/ar105_12_pdflatex3.log 2>&1
pdflatex -interaction=nonstopmode -halt-on-error main.tex > /tmp/ar105_12_pdflatex4.log 2>&1
echo "Compiled $(pwd)/main.pdf successfully."
