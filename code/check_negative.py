#!/usr/bin/env python3
"""
Negative-test check_prescription.py: corrupt the manuscript, one edit at a
time, and require the checker to notice.

WHY THIS EXISTS. A verification script that never actually reads the file it
claims to verify will certify anything, silently and forever. That is not a
hypothetical: an earlier version of check_prescription.py "verified" three of
the paper's central equations by comparing SymPy against SymPy, never opening
the .tex at all. Seeding a corruption is what exposed it. Every check that
reads the manuscript therefore has to be shown to FAIL on a manuscript that
deserves to fail, and that demonstration belongs in the repository rather than
in somebody's shell history.

WHAT IT GUARANTEES. check_prescription.py registers, in TEXCHECKS, the label of
every check that parses the manuscript. This script requires:

  1. every label in TEXCHECKS is exercised by at least one corruption here --
     so a newly added manuscript check cannot go silently untested;
  2. each corruption actually changes the .tex (a sed that matches nothing
     would otherwise look like a passing test);
  3. the checker exits non-zero on each corrupted copy, and names the label
     it was supposed to catch.

Checks that verify the derivation against itself, rather than against the
manuscript, are outside this script's scope and are not in TEXCHECKS -- they
would have to be tested by mutating the code, not the text.

    python3 check_negative.py
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TEX = os.path.join(HERE, os.pardir, "paper", "GSL_Temperature_Prescription.tex")
CHECKER = os.path.join(HERE, "check_prescription.py")
PY = os.environ.get("PYTHON", sys.executable)

# label -> (description, literal old text, literal new text)
# The substitutions are literal, not regex, so a silent partial match is not
# possible; requirement (2) below catches any that stop matching.
CORRUPTIONS = {
    "eq:base": ("Lemma 1 coefficient 9/2 -> 9/3",
                r"\frac{9\pi}{2G}\,(1+\weff)^2", r"\frac{9\pi}{3G}\,(1+\weff)^2"),
    "eq:Sdoth": ("horizon term 3pi -> 2pi",
                 r"\frac{3\pi\,(1+\weff)\,f(H)}{H^3}",
                 r"\frac{2\pi\,(1+\weff)\,f(H)}{H^3}"),
    "eq:degenGH": ("general-f total H^4 -> H^3",
                   r"\frac{9\pi\,f(H)^2}{H^4\,f'(H)}",
                   r"\frac{9\pi\,f(H)^2}{H^3\,f'(H)}"),
    "eq:dSdA": ("entropy slope 8H -> 4H",
                r"\frac{dS_h}{dA}=\frac{f'(H)}{8H}",
                r"\frac{dS_h}{dA}=\frac{f'(H)}{4H}"),
    "eq:qk": ("1+q numerator 3 -> 2",
              r"\frac{3(1+\weff)f}{H f'}", r"\frac{2(1+\weff)f}{H f'}"),
    "eq:degenPL": ("power-law GH denominator 2-k -> 3-k",
                   r"\frac{(1+\weff)^2}{2-k}", r"\frac{(1+\weff)^2}{3-k}"),
    "eq:degen": ("power-law HK denominator 5-4k-3w -> 5-4k-2w",
                 r"\frac{(1+\weff)^2}{5-4k-3\weff}",
                 r"\frac{(1+\weff)^2}{5-4k-2\weff}"),
    "eq:theirbound": ("competing bound 2w -> 3w",
                      r"k\;\ge\;\frac{3\omega-1}{2\omega}",
                      r"k\;\ge\;\frac{3\omega-1}{3\omega}"),
    "eq:gap": ("exponent gap 3/2 -> 5/2",
               r"\Big(k-\tfrac32\Big)-\frac{k-2}{1+\omega}",
               r"\Big(k-\tfrac52\Big)-\frac{k-2}{1+\omega}"),
    "eq:split": ("split-ledger bound 5f_m -> 4f_m",
                 r"f_{\rm de}\left(2f_{\rm de}+5f_m\right)",
                 r"f_{\rm de}\left(2f_{\rm de}+4f_m\right)"),
    "w_min_GH": ("prose w_min(GH) -1.133 -> -1.134",
                 r"\wde\ge-1.133", r"\wde\ge-1.134"),
    "w_min_HK": ("prose w_min(HK) -1.092 -> -1.093",
                 r"\wde\ge-1.092", r"\wde\ge-1.093"),
    "signed_kodama_prose": ("signed-Kodama value -3pi/GH -> -4pi/GH",
                            r"\dot S_{\rm tot}=-3\pi/GH",
                            r"\dot S_{\rm tot}=-4\pi/GH"),
    "powerlaw_k_lt_2": ("drop the k<2 restriction from the power-law corollary",
                        r"for $k<2$ on their physical domains",
                        r"on their physical domains"),
}


def texchecks():
    out = subprocess.run([PY, CHECKER], env={**os.environ, "GSL_LIST_TEXCHECKS": "1"},
                         capture_output=True, text=True)
    return set(out.stdout.split())


def main():
    labels = texchecks()
    missing = labels - set(CORRUPTIONS)
    if missing:
        print("FAIL: manuscript checks with no corruption to exercise them:")
        for m in sorted(missing):
            print(f"        {m}")
        print("      add one to CORRUPTIONS, or the check is unverified.")
        return 1
    extra = set(CORRUPTIONS) - labels
    if extra:
        print(f"WARN: corruptions for checks that no longer exist: {sorted(extra)}")

    src = open(TEX, encoding="utf-8").read()
    fails = 0
    for label in sorted(CORRUPTIONS):
        desc, old, new = CORRUPTIONS[label]
        if old not in src:
            print(f"  [FAIL] {label}: corruption no longer matches the .tex "
                  f"({desc}) -- the test is vacuous")
            fails += 1
            continue
        with tempfile.TemporaryDirectory() as d:
            # the checker resolves refs.bib etc. relative to paper/, so mirror it
            paper = os.path.join(d, "paper")
            shutil.copytree(os.path.join(HERE, os.pardir, "paper"), paper)
            bad = os.path.join(paper, "GSL_Temperature_Prescription.tex")
            open(bad, "w", encoding="utf-8").write(src.replace(old, new, 1))
            r = subprocess.run([PY, CHECKER],
                               env={**os.environ, "GSL_TEX": bad},
                               capture_output=True, text=True)
            named = label in r.stdout
            if r.returncode != 0 and named:
                print(f"  [OK ] {label}: caught ({desc})")
            elif r.returncode != 0:
                print(f"  [FAIL] {label}: checker failed but did not name this "
                      f"check ({desc}) -- something else caught it")
                fails += 1
            else:
                print(f"  [FAIL] {label}: NOT CAUGHT ({desc})")
                fails += 1

    print(f"\n{len(CORRUPTIONS)} corruptions, {fails} not caught, "
          f"{len(labels)} manuscript checks all covered")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
