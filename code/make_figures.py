#!/usr/bin/env python3
"""Figures for GSL_Temperature_Prescription.

Panel (a) is the object of the paper: the (omega, k) plane under an equilibrium
prescription, against the same plane under the independent-temperature
prescription of arXiv:2608.10495. Their criterion forbids a region that ours
does not, and the Bekenstein-Hawking line k=1 falls inside it for phantom --
which is the disagreement, drawn.

Panel (b) shows why: entropy production is a perfect square in (1+w), touching
zero at the phantom divide and never crossing it, until k passes 2 and the
whole curve inverts.

Geometry of panel (a). With X = 5-4k-3w and D = 2(k-2), the Hayward-Kodama
temperature obeys sign(T_HK) = -sign(X/D) and sign(Sdot_tot) = sign(X). So

  k < 2 and k < (5-3w)/4   T_HK > 0, GSL satisfied identically   (degenerate)
  between the two curves   T_HK < 0, prescription undefined
  k > 2 and k > (5-3w)/4   T_HK > 0, GSL violated for every w    (excluded)

the two boundaries crossing at w = -1. Nothing here is hard-coded: the region
masks are evaluated from those two expressions.

    python make_figures.py [outdir]
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402
import numpy as np                                               # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "paper")

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
    "figure.dpi": 200,
})

C_OK, C_UNDEF, C_BAD, C_THEIRS = "#cfe3f7", "#e8e8e8", "#f6cdcd", "#b03030"


def sdot(k, w):
    """Sdot_tot up to the positive normalisation N(k,H); Eq. (2) of the paper."""
    return (1.0 + w)**2 / (5.0 - 4.0*k - 3.0*w)


def t_hk(k, w):
    """(1-q), proportional to T_HK; sign is what matters."""
    return -(5.0 - 4.0*k - 3.0*w) / (2.0*(k - 2.0))


fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.9, 2.9))

# ---------------------------------------------------------------- panel (a)
w = np.linspace(-2.0, -0.35, 900)
k = np.linspace(0.5, 3.0, 900)
W, K = np.meshgrid(w, k)

X = 5.0 - 4.0*K - 3.0*W
D = 2.0*(K - 2.0)
T = -X / D                       # proportional to T_HK
S = X                            # sign of Sdot_tot

region = np.full(W.shape, 1)     # 1 = undefined
region[(T > 0) & (S > 0)] = 0    # satisfied
region[(T > 0) & (S < 0)] = 2    # violated

ax.contourf(W, K, region, levels=[-0.5, 0.5, 1.5, 2.5],
            colors=[C_OK, C_UNDEF, C_BAD])

# the two boundaries, drawn from the same expressions
ax.axhline(2.0, color="k", lw=0.8, ls="-")
ax.plot(w, (5.0 - 3.0*w)/4.0, color="k", lw=0.8, ls="-")

# the competing criterion: forbidden where k < (3w-1)/(2w) for w < -1,
# and k > (3w-1)/(2w) for -1 < w < -1/3. Drawn as a boundary with arrows rather
# than a filled region: filling it buries the k=1 line, which is the whole point.
wp = w[w < -1.0]
wq = w[w > -1.0]
ax.plot(wp, (3.0*wp - 1.0)/(2.0*wp), color=C_THEIRS, lw=1.8)
ax.plot(wq, (3.0*wq - 1.0)/(2.0*wq), color=C_THEIRS, lw=1.8, ls="--")
for wa in (-1.85, -1.6, -1.35):
    ka = (3.0*wa - 1.0)/(2.0*wa)
    ax.annotate("", xy=(wa, ka - 0.42), xytext=(wa, ka - 0.04),
                arrowprops=dict(arrowstyle="-|>", color=C_THEIRS, lw=1.0))

ax.axhline(1.0, color="#1a1a1a", lw=1.0, ls=":")
ax.plot([-1.1], [1.0], marker="o", ms=5, mfc="w", mec="#1a1a1a", mew=1.2, zorder=5)
ax.annotate("Bekenstein--Hawking:\nexcluded by Ref. [7],\nadmitted here",
            xy=(-1.1, 1.0), xytext=(-0.92, 1.28), fontsize=6.5, ha="left",
            arrowprops=dict(arrowstyle="->", lw=0.7, color="#1a1a1a"))
ax.text(-1.62, 1.30, "forbidden\nby Ref. [7]", fontsize=6.5, color=C_THEIRS,
        ha="center", va="top")
ax.text(-1.93, 2.70, "GSL violated", fontsize=7)
ax.text(-1.30, 2.16, r"$T_{\rm HK}<0$", fontsize=7, color="#555555")
ax.text(-1.93, 0.62, "GSL satisfied identically", fontsize=7)

ax.set_xlabel(r"$w_{\rm eff}$")
ax.set_ylabel(r"entropy exponent $k$   ($S_h\propto A^k$)")
ax.set_xlim(-2.0, -0.35)
ax.set_ylim(0.5, 3.0)
ax.set_title("(a) the plane, under both prescriptions", fontsize=8)

# ---------------------------------------------------------------- panel (b)
wv = np.linspace(-2.0, -0.35, 2000)
for kv, style in ((1.0, "-"), (1.5, "-"), (1.9, "-"), (2.5, "--")):
    s_ = sdot(kv, wv)
    # show only the physical domain: outside it the prescription is undefined,
    # and the divergence there is T_HK -> 0, not a feature of the entropy.
    s_ = np.where(t_hk(kv, wv) > 0, s_, np.nan)
    bx.plot(wv, s_, style, lw=1.3, label=f"$k={kv:g}$")

bx.axhline(0.0, color="k", lw=0.6)
bx.axvline(-1.0, color="#888888", lw=0.6, ls=":")
bx.plot([-1.0], [0.0], marker="o", ms=4, mfc="w", mec="k", mew=1.0, zorder=5)
bx.set_yscale("symlog", linthresh=0.05, linscale=0.6)
bx.set_ylim(-60.0, 60.0)
bx.annotate("touches zero at $w_{\\rm eff}=-1$,\nnever crosses", xy=(-1.0, 0.0),
            xytext=(-1.92, -0.9), fontsize=6.5,
            arrowprops=dict(arrowstyle="->", lw=0.7))
bx.text(-0.72, -18.0, "$k>2$: negative\nthroughout", fontsize=6.5, color="#b03030")
bx.set_xlabel(r"$w_{\rm eff}$")
bx.set_ylabel(r"$\dot S_{\rm tot}\,/\,\mathcal{N}_{\rm HK}(k,H)$   (symlog)")
bx.set_xlim(-2.0, -0.35)
bx.legend(loc="upper left", frameon=False, ncol=2)
bx.set_title("(b) entropy production is a perfect square", fontsize=8)

fig.tight_layout()
path = os.path.join(OUT, "fig1_prescription_plane.pdf")
fig.savefig(path, bbox_inches="tight")
print(f"  wrote {os.path.normpath(path)}")

# ---------------------------------------------------------- sanity assertions
# The figure must not disagree with the theorem it illustrates.
assert sdot(1.0, -1.1) > 0 and t_hk(1.0, -1.1) > 0, "k=1 phantom should pass"
assert sdot(2.5, -1.1) < 0 and t_hk(2.5, -1.1) > 0, "k=2.5 should violate at T_HK>0"
assert abs(sdot(1.0, -1.0)) < 1e-15, "perfect square must vanish at w=-1"
kstar = lambda x: (3.0*x - 1.0)/(2.0*x)                          # noqa: E731
assert kstar(-1.1) > 1.0, "Ref. [7] must exclude k=1 at w=-1.1"
assert abs(kstar(-1.0) - 2.0) < 1e-12, "their bound must tend to k=2 at the divide"
print("  figure assertions passed")
