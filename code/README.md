# GSL class inequality for entropic dark energy — analysis code

Symbolic verification and posterior-weighted margin analysis for the paper
*The Generalized Second Law as a Class Inequality for Entropic Dark Energy*
(Pandev 2026): `gsl_verify.py`, `margin_scan.py`, `extract_chains.py`.

Alongside these sit tools written during the same work and useful on their own:
`cruz_comparison.py` (reconciliation with arXiv:2608.10495),
`check_prescription.py` and `check_negative.py` (manuscript checking), and
`make_figures.py`.

This repository contains only what is needed to reproduce the paper's results:
the scripts, the vendored DESI DR2 chain extracts they read, and the
provenance record for those extracts. Nothing else.

## Requirements

```
pip install -r requirements.txt      # numpy, matplotlib, sympy
```
Tested with Python 3.12, numpy 2.5.1, matplotlib 3.10, sympy 1.14.0.

## Layout

- `gsl_verify.py` — SymPy verification of the analytic results, as 80
  assertions grouped by theorem (T1, T2, T4, T3, T5/T6, gamma-lemma). The
  through-line: the baseline is a perfect square in `(1+w_eff)` and so tests
  nothing (T1); dropping dark energy's bulk entropy breaks the square and
  leaves the phantom bound `w_min = (Om+2)/(3 Om^2 - Om - 2)` (T3). See
  *What is and is not verified* below for the exact coverage.
- `margin_scan.py` — the margin analysis and the kill-region figure. Computes,
  per posterior sample, the minimum over redshift of `w(z) - w_min(Om(z))` for
  all three bounds — sharp T3 under Gibbons--Hawking, sharp T3 under
  Hayward--Kodama, and the robust T6 tier; reports credible quantiles and the
  Mahalanobis distance-to-kill; writes the three manuscript figures.
- `check_prescription.py` — parses displayed equations out of a LaTeX
  manuscript and requires each to be symbolically equal to a re-derivation. An
  equation it cannot parse is reported UNVERIFIED and never counted as a pass.

- `check_negative.py` — corrupts a manuscript one edit at a time and requires
  `check_prescription.py` to fail on the specific check that edit breaks, so a
  check which never reads the file cannot pass silently.

- `cruz_comparison.py` — reconciles the paper's degeneracy lemma with the
  thermodynamic selection criterion of arXiv:2608.10495, rebuilt from that
  paper's own displayed equations.

- `extract_chains.py` — regenerates the vendored chain extracts in `data/`
  from an upstream copy of the official DESI chains. Not needed to reproduce
  the results; the extracts are committed.

## Data

`data/` carries the official DESI DR2 `w0wa`CDM products (DESI DR2 BAO +
Planck 2018 low-l TT/EE + NPIPE CamSpec TTTEEE + ACT-DR6 lensing + one SN
sample), downloaded from

    https://data.desi.lbl.gov/public/papers/y3/bao-cosmo-params/cobaya/base_w_wa/

- `*_chain.txt.gz` — `(weight, w0, wa, Omega_m)` extracts of **all four**
  official chains per dataset (ESS 3.7–6.6 x 10^4). These are the only data
  files needed: everything in the paper is computed from them, and no central
  values are hard-coded anywhere. They carry the `Omega_m`–`(w0,wa)`
  correlation that the published `.covmat` cannot, since `Omega_m` is a derived
  parameter and is absent from it.

Provenance, per-file SHA256 and a comparison of the weighted means against the
official `.margestats`: `data/CHAINS_PROVENANCE.txt`. Rebuild from the public
release with `python extract_chains.py` (needs network; the extracts are
committed so reproducing the paper does not).

## Reproducing

```
python gsl_verify.py          # first paper: symbolic assertions, pass/fail
python margin_scan.py         # first paper: margin table and kill-region figure
python cruz_comparison.py     # reconciliation with arXiv:2608.10495
python check_prescription.py  # manuscript equations vs. the LaTeX source
python check_negative.py      # the manuscript checks fail when they should
```

`margin_scan.py` reproduces:

|           | GH mean | GH 2.5% | GH worst | HK mean | HK 2.5% | robust 2.5% | d_kill |
|-----------|---------|---------|----------|---------|---------|-------------|--------|
| Pantheon+ | +0.299  | +0.194  | +0.051   | +0.247  | +0.152  | +0.493      | 5.25σ  |
| DESY5     | +0.372  | +0.282  | +0.158   | +0.310  | +0.235  | +0.591      | 6.58σ  |
| Union3    | +0.430  | +0.307  | +0.104   | +0.358  | +0.256  | +0.620      | 5.17σ  |

`d_kill` is evaluated in the full `(w0, wa, Omega_m)` space, not at fixed
`Omega_m`: the correlation `corr(w0, Omega_m) = +0.6 to +0.82` shortens the
distance to falsification by 0.3–0.4 sigma, in the optimistic direction.

No posterior sample violates any of the three bounds. GH is the Gibbons--Hawking
sharp tier (pre-registered, most permissive), HK the strictly tighter
Hayward--Kodama sharp tier, robust the assumption-light T6 tier.

## What is and is not verified

`gsl_verify.py` runs 80 assertions and exits non-zero on any failure. Covered:
T1 (flat and arbitrary `k`, both temperatures), T2 (flat and arbitrary `k`)
including the prescription-independence of the `eps` terms, T4 including the
sign on `w in (-1/9, 1/3)`, T3 (flat, arbitrary `k` in `f_i` form, and with
radiation in the bulk) together with the sign of `d/dw_de` that fixes the
*direction* of the inequality, T3 under the Hayward--Kodama temperature
including that it is strictly tighter than the Gibbons--Hawking branch and that
both share the `Om -> 0` limit, the equilibrium rate and the exact ODE integration behind T5, the T6 robust
tier, the classification of which results are prescription-dependent, the quantitative
no-Big-Rip bound including the saturating-trajectory integration, every displayed
intermediate step of the paper's proof appendix, and the exact cross-term cancellation in the gamma-lemma.

Curvature needs no `k` symbol: the Friedmann constraint is equivalent to
`rA^2 = 3/(8 pi G rho)`, so eliminating `rA` in favour of the total density
imposes it for arbitrary `k`.

The T5 duration bound is now covered too: the saturating ODE `dx/dN = A(1+x)`
is integrated exactly and `N_max = ln[2/(1+x0)]/A` is checked against it.

**Not** machine-checked: the interior Bousso/D-bound, which is a cited premise
rather than a derived result, and is the only ingredient of T5 the deposit does
not establish.

## Pre-registered kill condition

    w_de(z <~ 0.2) < -1 - 3 Om_m^2 / [(1 - Om_m)(2 + 3 Om_m)]

(= -1.133 at Om_m = 0.30) falsifies the split-entropy entropic dark energy
class. Registered at tag `preregistration-v1`.

This is the Gibbons--Hawking form, which is the *more permissive* of the two
sharp branches: the Hayward--Kodama bound is strictly tighter
(-1.092 at Om_m = 0.30), so anything falsifying the class under GH falsifies it
under HK as well. Registering the permissive branch keeps the kill condition
conservative with respect to a prescription choice that remains contested.
