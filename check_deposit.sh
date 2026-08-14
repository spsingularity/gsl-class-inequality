#!/bin/sh
# The public deposit (code/) must contain reproduction material and nothing
# else. Right now that holds only because everything private happens to live at
# the repository root -- which is not a guarantee, just a coincidence of layout.
# This enforces it against an explicit allowlist, so anything new in code/ has
# to be declared here deliberately.
#
# In particular check_manuscript.py and run_checks.sh stay out: they validate
# the manuscript rather than reproducing a result, and check_manuscript.py needs
# the .tex, which is not deposited. Adding them would also break the deposit's
# run-standalone property.
cd "$(dirname "$0")" || exit 1

ALLOWED="
.gitignore
CITATION.cff
LICENSE
README.md
requirements.txt
check_negative.py
check_prescription.py
cruz_comparison.py
extract_chains.py
gsl_verify.py
make_figures.py
margin_scan.py
data/CHAINS_PROVENANCE.txt
data/desi_dr2_w0wa_desy5sn_chain.txt.gz
data/desi_dr2_w0wa_pantheonplus_chain.txt.gz
data/desi_dr2_w0wa_union3_chain.txt.gz
"

fail=0

# 1. nothing in code/ that is not on the allowlist.
# Skip what code/.gitignore already excludes -- __pycache__, *.pyc and figures/
# are produced by running the code and are never part of the deposit.
actual=$(cd code && find . -type f \
         -not -path '*/.git/*' -not -path '*/__pycache__/*' \
         -not -path './figures/*' -not -name '*.pyc' -not -name '.DS_Store' \
         | sed 's|^\./||' | sort)
for f in $actual; do
    if ! echo "$ALLOWED" | grep -qx "$f"; then
        echo "FAIL: code/$f is not on the deposit allowlist"
        fail=1
    fi
done

# 2. everything on the allowlist is actually present
for f in $ALLOWED; do
    [ -f "code/$f" ] || { echo "FAIL: allowlisted code/$f is missing"; fail=1; }
done

# 3. named private files must never appear under code/, under any path
for p in check_manuscript.py run_checks.sh check_deposit.sh HANDOFF.md \
         REFERENCES_AUDIT.md; do
    found=$(cd code && find . -name "$p" -not -path '*/.git/*' | head -1)
    [ -z "$found" ] || { echo "FAIL: private file $p present in deposit"; fail=1; }
done

# 4. no manuscript sources or working-notes directory, whatever they are named
stray=$(cd code && find . -type f \( -name '*.tex' -o -name '*.bib' -o -name '*.aux' \
        -o -name '*.pdf' -o -path '*/notes/*' \) -not -path '*/.git/*' | head -5)
[ -z "$stray" ] || { echo "FAIL: manuscript/notes material in deposit:"; \
                     echo "$stray" | sed 's|^|  |'; fail=1; }

if [ "$fail" -eq 0 ]; then
    echo "OK  deposit contains $(echo "$actual" | wc -l | tr -d ' ') files, all allowlisted"
else
    exit 1
fi
