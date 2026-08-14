#!/bin/sh
# Build the manuscript and verify the PRODUCT, not the log.
#
# A single pdflatex pass after the .aux has been removed silently produces a
# PDF in which every cross-reference renders as "??" -- while an earlier log
# still shows zero undefined references. So: never clean before the final
# passes, and grep the rendered text as the acceptance test.
#
# Takes the manuscript basename as an optional argument so the repository can
# build more than one paper from the same shared refs.bib; defaults to the
# original submission.
set -e
N=${1:-GSL_Class_Inequality_Entropic_Dark_Energy}

pdflatex -interaction=nonstopmode "$N.tex" > /dev/null 2>&1 || true
bibtex "$N" > /dev/null 2>&1 || true
pdflatex -interaction=nonstopmode "$N.tex" > /dev/null 2>&1 || true
pdflatex -interaction=nonstopmode "$N.tex" > /dev/null 2>&1 || true

fail=0
qq=$(pdftotext "$N.pdf" - 2>/dev/null | grep -c '??' || true)
und=$(grep -ciE 'Reference .* undefined' "$N.log" || true)
cit=$(grep -ciE 'Citation .* undefined' "$N.log" || true)
ovf=$(grep -cE 'Overfull \\hbox' "$N.log" || true)
pgs=$(grep -o 'Output written[^(]*([0-9]* pages' "$N.log" | grep -o '[0-9]* pages' || true)

[ "$qq"  -eq 0 ] || { echo "FAIL: $qq '??' in the rendered PDF"; fail=1; }
[ "$und" -eq 0 ] || { echo "FAIL: $und undefined references"; fail=1; }
[ "$cit" -eq 0 ] || { echo "FAIL: $cit undefined citations"; fail=1; }
[ "$ovf" -eq 0 ] || { echo "WARN: $ovf overfull boxes"; }

# keep .aux and .bbl; remove only what is safe to remove
rm -f "$N.blg" "$N.out" "${N}Notes.bib"

if [ "$fail" -eq 0 ]; then
    echo "OK  $N: $pgs, no '??', no undefined references or citations"
else
    exit 1
fi
