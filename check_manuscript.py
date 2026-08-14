#!/usr/bin/env python3
"""
Verify that every number asserted in the manuscript prose is one the code
actually produces -- and that no superseded value survives anywhere in the file.

The rule this enforces: NOTHING here hard-codes an expected answer. Every
target is recomputed from code/ (or from physical constants) at run time, then
formatted to the manuscript's own precision and required to appear in the .tex.
If a derivation changes, this script starts failing until the prose is updated;
if the prose is edited to a wrong value, it fails immediately.

Two kinds of check:

  MATCH       a quantity is recomputed and must appear in the .tex.
  NO-STALE    every occurrence of a *shaped* literal (a distance-to-kill
              "N.NNsigma", a margin "+0.NNN" in the results table, an
              assertion count) must equal one of the recomputed values.
              This catches a number that was right once and was superseded,
              which a per-claim check cannot see.

Exit status is non-zero if any check fails.

    python3 check_manuscript.py
"""
import math
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, "code")
TEX = os.path.join(HERE, "paper",
                   "GSL_Class_Inequality_Entropic_Dark_Energy.tex")
sys.path.insert(0, CODE)

import numpy as np                                          # noqa: E402
import margin_scan as M                                     # noqa: E402

FAILS, CHECKS = [], []
AMBIGUOUS = []


def _present(s, near=None, window=500):
    """True if `s` appears in the .tex, ignoring LaTeX glue around it.

    The manuscript writes the same number as "$x=-1.092$", "$x\\simeq1.4$",
    "$\\lesssim5$" and "$0.017$--$0.034$". Matching the bare token with digit
    boundaries catches all of them without matching 0.19 inside 0.194.

    `near` scopes the search to a window around an anchor phrase. Without it a
    short token can be satisfied by an unrelated occurrence elsewhere in the
    paper, so the check passes while the claim it is supposed to police is
    wrong. Anchoring makes the check positional: it verifies *that* sentence
    rather than the file as a whole.
    """
    # Stripping the $...$ glue is necessary -- the manuscript embeds numbers in
    # larger math blocks -- but a bare "2.3" then also matches inside
    # "2.3\\times10^{122}", letting a check on a plain quantity be satisfied by an
    # unrelated order-of-magnitude. Exclude a following \\times unless the caller
    # asked for one.
    tok = re.escape(s.lstrip("$").rstrip("$"))
    tail = r'(?![0-9])' if "times" in s else r'(?![0-9])(?!\\times)'
    pat = r'(?<![0-9.])' + tok + tail
    if near is None:
        return re.search(pat, TEXT) is not None
    for m in re.finditer(re.escape(near), TEXT):
        seg = TEXT[max(0, m.start() - window): m.end() + window]
        if re.search(pat, seg):
            return True
    return False


def _occurrences(s):
    """How many times the token appears -- >1 means the check is ambiguous."""
    tok = re.escape(s.lstrip("$").rstrip("$"))
    tail = r'(?![0-9])' if "times" in s else r'(?![0-9])(?!\\times)'
    return len(re.findall(r'(?<![0-9.])' + tok + tail, TEXT))


def match(label, value, fmt="%s", note="", near=None):
    """Recomputed `value`, formatted, must appear in the .tex.

    Pass `near` to require it near an anchor phrase rather than anywhere.
    """
    s = fmt % value
    ok = _present(s, near)
    n = _occurrences(s)
    if ok and near is None and n > 1:
        AMBIGUOUS.append((label, s, n))
    CHECKS.append((ok, "MATCH", label, s, note))
    if not ok:
        FAILS.append((label, s, note))
    return ok


def match_any(label, values, fmt="%s", note="", near=None):
    """At least one formatting of `values` must appear (for ranges/rounding)."""
    ss = [fmt % v for v in values]
    ok = any(_present(s, near) for s in ss)
    if ok and near is None:
        for s in ss:
            if _present(s) and _occurrences(s) > 1:
                AMBIGUOUS.append((label, s, _occurrences(s)))
                break
    CHECKS.append((ok, "MATCH", label, " or ".join(ss), note))
    if not ok:
        FAILS.append((label, " or ".join(ss), note))
    return ok


def no_stale(label, pattern, allowed, region=None, note=""):
    """Every literal matching `pattern` must be in the recomputed `allowed` set."""
    found = set(re.findall(pattern, region if region is not None else TEXT))
    bad = sorted(found - set(allowed))
    ok = not bad
    CHECKS.append((ok, "NO-STALE", label,
                   "%d literal(s) checked" % len(found),
                   note + ((" superseded: " + ", ".join(bad)) if bad else "")))
    if not ok:
        FAILS.append((label, "superseded value(s) present: " + ", ".join(bad), note))
    return ok


# --------------------------------------------------------------- inputs
TEXT = open(TEX).read()

# Physical constants, not fitted values: S_h from the Hubble radius, and the
# Egan & Lineweaver interior entropy, which is a cited measurement.
C, H0, LP = 2.998e8, 67.5e3/3.086e22, 1.616e-35
S_H = math.pi*(C/H0/LP)**2
S_IN = 3.1e104                       # Egan & Lineweaver 2010, cited in the paper

# gsl_verify.py is the upstream source for anything symbolic; run it once.
_res = subprocess.run([sys.executable, os.path.join(CODE, "gsl_verify.py")],
                      capture_output=True, text=True, cwd=CODE)
VERIFY_OUT, VERIFY_RC = _res.stdout, _res.returncode

# ------------------------------------------------------- recompute from code
summ = {k: M.chain_summary(c) for k, c in M.COMBOS.items()}
dk = {k: M.distance_to_kill(c) for k, c in M.COMBOS.items()}
dkhk = {k: M.distance_to_kill(c, hk=True) for k, c in M.COMBOS.items()}
ORDER = ["PantheonPlus", "DESY5", "Union3"]

# mean Omega_m per dataset, from the chains -- not from a table in the paper
om = {}
for k, c in M.COMBOS.items():
    wt, w0, wa, o = M.load_chain(c)
    om[k] = float(np.average(o, weights=wt))

print("recomputed from code/ (nothing below is hard-coded):")
for k in ORDER:
    s = summ[k]
    print("  %-13s GH %+.4f/%+.4f/%+.4f  HK %+.4f/%+.4f  rob %+.4f  d %.3f/%.3f  Om %.4f"
          % (k, s['sharp_mean'], s['sharp_lo'], s['sharp_min'],
             s['hk_mean'], s['hk_lo'], s['robust_lo'], dk[k], dkhk[k], om[k]))
print()

# ------------------------------------------------------------- the table
for k in ORDER:
    s = summ[k]
    for lab, v in [("GH mean", s['sharp_mean']), ("GH 2.5%", s['sharp_lo']),
                   ("GH worst", s['sharp_min']), ("HK mean", s['hk_mean']),
                   ("HK 2.5%", s['hk_lo']), ("robust 2.5%", s['robust_lo'])]:
        match("table %s %s" % (k, lab), v, "$%+.3f$")
    match("table %s d_kill GH" % k, dk[k], "$%.2f\\sigma$")
    match("table %s d_kill HK" % k, dkhk[k], "$%.2f\\sigma$")

# ------------------------------------------------------------ prose: data
match_any("prose ESS (Pantheon+)", [summ["PantheonPlus"]['ess']/1e4], "$%.1f$")
match_any("prose ESS (DESY5)", [summ["DESY5"]['ess']/1e4], "$%.1f$")
match_any("prose ESS (Union3)", [summ["Union3"]['ess']/1e4], "%.1f\\times10^4")
for k in ORDER:
    match("prose corr(w0,Om) %s" % k, summ[k]['corr_w0_om'], "$%+.2f$")
match("prose headline GH 2.5%", min(summ[k]['sharp_lo'] for k in ORDER),  # noqa: E128
      "$+%.2f$", "smallest across datasets")
match("prose headline HK 2.5%", min(summ[k]['hk_lo'] for k in ORDER), "$+%.2f$")
match("prose headline robust", min(summ[k]['robust_lo'] for k in ORDER), "$+%.2f$")
match("prose worst sample (GH)", min(summ[k]['sharp_min'] for k in ORDER), "$+%.2f$")
match("prose worst sample (HK)", min(
    M.cpl_margins_vec(*M.load_chain(M.COMBOS[k])[1:])[3].min(axis=1).min()
    for k in ORDER), "$+%.2f$")

# -------------------------------------------------------- prose: the bounds
match("w_min GH at Om=0.3", float(M.w_min_sharp(0.3)), "$%.3f$",
      near="w_{\\min}(0.3)=")
match("w_min HK at Om=0.3", float(M.w_min_hk(0.3)), "$%.3f$")
match_any("w_min GH at measured Om (low)",
          [float(M.w_min_sharp(om["PantheonPlus"]))], "$%.2f$")
match_any("w_min GH at measured Om (high)",
          [float(M.w_min_sharp(om["Union3"]))], "$%.2f$")

# ------------------------------------------- prose: quantitative no-Big-Rip
growth = {k: math.exp(0.75*(om[k]/(1-om[k]))**2) for k in ORDER}
for k in ORDER:
    match("growth bound %s" % k, 100*(growth[k]-1), "$%.1f\\%%$")
match("growth bound at Pantheon+ Om", growth["PantheonPlus"], "$%.3f$",
      near="the bound is")
match("growth bound ceiling", math.ceil(max(growth.values())*100-100),
      "under $%d\\%%$", "must exceed every dataset")


def saturating(fm0, dN=1e-4, Nmax=40.0):
    N, y, r0 = 0.0, 0.0, fm0/(1-fm0)
    for _ in range(int(Nmax/dN)):
        rm, rde = r0*math.exp(-3*N), math.exp(y)
        fm, fde = rm/(rm+rde), rde/(rm+rde)
        y += 9*fm**2/(fde*(2*fde+5*fm))*dN
        N += dN
    return math.exp(y)


match("saturating trajectory at Pantheon+ Om",
      saturating(om["PantheonPlus"]), "$%.3f$")

# ----------------------------------------------- prose: entropy accounting
match("horizon entropy S_h", S_H/1e122, "$%.1f\\times10^{122}$")
match("interior entropy S_in", S_IN/1e104, "$%.0f\\times10^{104}$")
match("x_0 = S_in/S_h", S_IN/S_H/1e-18, "$%.1f\\times10^{-18}$")
match("horizon cost per e-fold at |1+w|=0.1", 3*0.1*S_H/1e121,
      "$%.0f\\times10^{121}$")
match("budget-permitted duration", S_IN/(3*0.1*S_H)/1e-18,
      "$%.0f\\times10^{-18}$")
match("budget one-e-fold threshold", S_IN/(3*S_H)/1e-19, "$%.0f\\times10^{-19}$")
match("duration bound at w=-1.1", math.log(2)/(3*0.1), "$%.1f$")
match("duration bound at w=-1.05", math.log(2)/(3*0.05), "$%.1f$")
orders = round(math.log10(S_H/S_IN))   # the holographic ceiling vs the budget
match("ratio in words", {18: "eighteen"}.get(orders, str(orders)),
      "%s orders", "log10 = %d" % orders)

# ------------------------------------------------------- prose: radiation
# Parsed from gsl_verify.py's own output rather than restated here, so the
# manuscript and the verification suite cannot drift apart.
_rad = re.search(r'radiation shift at z = 0 is ~1e-4 \(measured ([0-9.e+-]+)\)', VERIFY_OUT)
if _rad:
    match("radiation shift", float(_rad.group(1))/1e-4, "$%.1f\\times10^{-4}$",
          "parsed from gsl_verify.py output")
else:
    FAILS.append(("radiation shift", "could not parse from gsl_verify.py output", ""))
    CHECKS.append((False, "MATCH", "radiation shift", "unparsed", ""))

# -------------------------------------------------------- prose: forecast
for k, lab in [("PantheonPlus", "low"), ("DESY5", "high")]:
    match("forecast shrink factor (%s)" % lab, dk[k]/2, "$%.1f$")
s0 = {}
for k, c in M.COMBOS.items():
    wt, w0, wa, o = M.load_chain(c)
    s0[k] = float(np.sqrt(np.cov(w0, aweights=wt)))
match("forecast sigma(w0) target low", min(s0[k]/(dk[k]/2) for k in ORDER),
      "$%.3f$")
match("forecast sigma(w0) target high", max(s0[k]/(dk[k]/2) for k in ORDER),
      "$%.3f$")

# ---------------------------------------------- assertion count in Appendix
npass = VERIFY_OUT.count("PASS")
match("Appendix: assertion count", npass, "runs %d checks",
      "gsl_verify.py exit=%d" % VERIFY_RC)
if VERIFY_RC != 0:
    FAILS.append(("gsl_verify.py", "exited %d" % VERIFY_RC, ""))

# ------------------------------------------------------- superseded values
# Scope each scan to the region where that literal shape carries that meaning.
TABLE = re.search(r'\\begin\{table\*\}.*?\\end\{table\*\}', TEXT, re.S).group(0)

allowed_sigma = {"%.2f" % v for v in list(dk.values()) + list(dkhk.values())}
no_stale("no superseded distance-to-kill (results table)",
         r'\$([0-9]+\.[0-9]+)\\sigma\$', allowed_sigma, region=TABLE,
         note="every N.NNsigma in the table must be a current d_kill")

allowed_margin = set()
for k in ORDER:
    st = summ[k]
    for v in [st['sharp_mean'], st['sharp_lo'], st['sharp_min'],
              st['hk_mean'], st['hk_lo'], st['robust_lo']]:
        allowed_margin.add("%+.3f" % v)
no_stale("no superseded margin (results table)",
         r'\$([+-][0-9]\.[0-9]{3})\$', allowed_margin, region=TABLE,
         note="every 3-decimal margin in the table must be current")

no_stale("no superseded assertion count", r'runs ([0-9]+) checks', {str(npass)})

# ----------------------------------------------------------------- report
print("%-4s %-9s %-42s %s" % ("", "kind", "check", "value / note"))
print("-"*104)
for ok, kind, label, val, note in CHECKS:
    print("%-4s %-9s %-42s %s%s" % ("ok" if ok else "FAIL", kind, label, val,
                                    ("   [%s]" % note) if note else ""))
print()
if AMBIGUOUS:
    print("AMBIGUOUS (token occurs more than once, so the check can be satisfied")
    print("by an unrelated occurrence -- anchor these with near=)")
    for label, s, n in AMBIGUOUS:
        print("  %-42s %-14s appears %dx" % (label, s, n))
    print()
print("%d checks, %d failures, %d ambiguous"
      % (len(CHECKS), len(FAILS), len(AMBIGUOUS)))
if FAILS:
    print("\nFAILURES")
    for label, val, note in FAILS:
        print("  %-42s %s %s" % (label, val, note))
    sys.exit(1)
print("manuscript agrees with the code on every recomputed number.")
