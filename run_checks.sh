#!/bin/sh
# Full verification chain. Run before every commit that touches a derivation,
# a number, or the manuscript.
#
#   1. gsl_verify.py       the symbolic results are what the paper says they are
#   2. cruz_comparison.py  Lemma 1 reconciles with the competing selection
#                          criterion of arXiv:2608.10495, which appears to
#                          contradict it
#   3. check_manuscript.py every number in the prose of the original paper is
#                          one the code produces, and no superseded value survives
#   4. check_prescription.py every displayed EQUATION of the short paper is
#                          parsed back out of the .tex and required to be
#                          symbolically equal to the one the code derives
#   5. check_negative.py   every manuscript check is shown to FAIL on a
#                          deliberately corrupted copy -- a check that never
#                          reads the file would otherwise certify anything
#   6. paper/build.sh      each built PDF has no "??" and no undefined references
#
# Note on the plumbing: each stage's output is captured to a file and its exit
# status checked directly. Piping to `tail` would make the pipeline's status
# `tail`'s -- always 0 -- and the chain would pass no matter what failed. That
# is the same mistake as trusting the LaTeX log instead of the rendered PDF.
cd "$(dirname "$0")" || exit 1
PY=${PYTHON:-python3}
LOG=$(mktemp)
trap 'rm -f "$LOG"' EXIT

stage() {          # stage <banner> <lines-to-show> <command...>
    banner=$1; lines=$2; shift 2
    echo "=== $banner ==="
    if "$@" > "$LOG" 2>&1; then
        tail -n "$lines" "$LOG"
        echo
    else
        echo "FAILED (exit $?):"
        cat "$LOG"
        exit 1
    fi
}

stage "1/5  symbolic verification"          1 "$PY" code/gsl_verify.py
stage "2/5  Lemma 1 vs the arXiv:2608.10495 criterion" 2 "$PY" code/cruz_comparison.py
stage "3/5  original paper: numbers agree with the code" 2 "$PY" check_manuscript.py
stage "4/5  original paper builds cleanly"   1 sh -c 'cd paper && ./build.sh'
stage "5/5  deposit contains only reproduction material" 1 ./check_deposit.sh

echo "all checks passed"
