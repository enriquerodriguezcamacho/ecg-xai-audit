#!/usr/bin/env bash
# report/main.md (+ metadata.yaml, references.bib) -> report/main.pdf (D-025).
# pandoc 2.9 has no built-in citeproc and pandoc-citeproc / pandoc-crossref are not installed, so pandoc writes LaTeX
# with natbib citations and the PDF is built with xelatex -> bibtex -> xelatex x2 (what latexmk would do). LaTeX numbers
# figures and tables; cross-references use \label / \cref written in the Markdown. Build files go to report/build/.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../report"
mkdir -p build
pandoc main.md metadata.yaml --standalone --natbib --pdf-engine=xelatex -o build/main.tex
cp references.bib build/
cd build
export TEXINPUTS=".:../:${TEXINPUTS:-}"
run() { xelatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null || { tail -40 main.log; exit 1; }; }
run
bibtex main >/dev/null || { cat main.blg; exit 1; }
run
run
cp main.pdf ../main.pdf
grep -E "^LaTeX Warning: (Reference|Citation)" main.log || true
echo "[report] report/main.pdf: $(pdfinfo ../main.pdf | awk '/^Pages/ {print $2}') pages"
