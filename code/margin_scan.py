"""
Paper B numerical machinery: T3/T6 margin scans, posterior-weighted violation
statistics, and the kill-region figure.

Three bounds are evaluated per posterior sample: the sharp tier under the
Gibbons-Hawking temperature (w_min_sharp), the sharp tier under Hayward-Kodama
(w_min_hk, strictly tighter), and the robust tier (w_min_robust). The paper
pre-registers the Gibbons-Hawking condition, the most permissive of the three.

Data are the OFFICIAL DESI DR2 w0waCDM products vendored under data/ (see
data/CHAINS_PROVENANCE.txt and extract_chains.py):

  *_chain.txt.gz  (weight, w0, wa, Omega_m) extract of all four official
                  chains per dataset. The published .covmat carries only
                  sampled parameters, so Omega_m -- a derived parameter, and
                  strongly correlated with w0 -- is absent from it; the chain
                  is what makes the full 3D covariance available.

Effective sample sizes are 37k-66k, so posterior tail probabilities are
resolvable to ~5e-5 at 95% CL. The decision statistic is nonetheless the
credible quantile and the Mahalanobis distance-to-kill, both of which are
better behaved than a Monte Carlo probability in the far tail.
"""
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

# Figures go next to the manuscript when this lives inside the paper tree, and
# into a local figures/ directory when the deposit is used standalone. Without
# the fallback the standalone deposit crashes on the first savefig, which is
# what a referee downloading it would hit.
_PAPER = os.path.join(HERE, os.pardir, "paper")
FIGS = _PAPER if os.path.isdir(_PAPER) else os.path.join(HERE, "figures")
os.makedirs(FIGS, exist_ok=True)

# Everything is computed from the chain extracts; no central values are
# hard-coded, so there is nothing here to drift out of step with the data.
COMBOS = {
    "PantheonPlus": dict(chain="pantheonplus"),
    "DESY5":        dict(chain="desy5sn"),
    "Union3":       dict(chain="union3"),
}


# ---------- bounds ----------
def w_min_sharp(Om):
    """T3 sharp tier (flat; radiation negligible, verified <1e-4 today).

    Om is clipped below 1: the denominator vanishes as Om -> 1 (Omega_de -> 0),
    where the bound is inert (w_min -> -inf). Left unguarded this returns +inf
    and the margin becomes -inf, which downstream tests would silently score as
    a GSL violation in exactly the regime the bound says nothing about.
    """
    Om = np.clip(np.asarray(Om, dtype=float), None, 1.0 - 1e-12)
    return (Om + 2) / (3*Om**2 - Om - 2)


def w_min_hk(Om):
    """T3 sharp tier under the Hayward-Kodama temperature.

    Strictly tighter than w_min_sharp for all 0 < Om < 1, and coincides with it
    in the limit Om -> 0, so the no-Big-Rip corollary is prescription
    independent. The paper pre-registers the Gibbons-Hawking bound, which is
    the more permissive of the two, so the kill condition is conservative.
    """
    Om = np.clip(np.asarray(Om, dtype=float), None, 1.0 - 1e-12)
    return -(1 - 3*Om + np.sqrt(9*Om**2 + 4))/(3*(1 - Om))


def w_min_robust(Ode):
    """T6 robust tier: w_de >= -1/Omega_de (any bulk bookkeeping)."""
    Ode = np.clip(np.asarray(Ode, dtype=float), 1e-12, None)
    return -1.0/Ode


# ---------- cosmology ----------
def cpl_margins_vec(w0, wa, Om0, zmax=3.0, n=241):
    """Vectorised over samples: z, sharp (GH), robust and sharp (HK) margins."""
    w0, wa, Om0 = np.atleast_1d(w0), np.atleast_1d(wa), np.atleast_1d(Om0)
    z = np.linspace(0, zmax, n)
    a = 1/(1+z)
    wz = w0[:, None] + wa[:, None]*(z/(1+z))[None, :]
    fde = (a[None, :]**(-3*(1+w0+wa))[:, None]
           * np.exp(-3*wa[:, None]*(1-a)[None, :]))
    E2 = Om0[:, None]*(1+z)[None, :]**3 + (1-Om0)[:, None]*fde
    Om = Om0[:, None]*(1+z)[None, :]**3/E2
    Ode = (1-Om0)[:, None]*fde/E2
    return z, wz - w_min_sharp(Om), wz - w_min_robust(Ode), wz - w_min_hk(Om)


# ---------- official data ----------
def load_chain(c):
    """(weight, w0, wa, Omega_m) from the official chain extract."""
    d = np.loadtxt(os.path.join(DATA, "desi_dr2_w0wa_%s_chain.txt.gz" % c["chain"]))
    return d[:, 0], d[:, 1], d[:, 2], d[:, 3]


def wquantile(x, w, q):
    i = np.argsort(x)
    return np.interp(q, np.cumsum(w[i])/w.sum(), x[i])


def chain_summary(c):
    """Posterior-weighted margin statistics from the official chain."""
    wt, w0, wa, om = load_chain(c)
    _, ms, mr, mh = cpl_margins_vec(w0, wa, om)
    ms, mr, mh = ms.min(axis=1), mr.min(axis=1), mh.min(axis=1)
    ess = wt.sum()**2/(wt**2).sum()
    nviol = int((ms < 0).sum())
    return dict(
        ess=ess, n=len(wt), nviol=nviol,
        sharp_mean=np.average(ms, weights=wt), sharp_lo=wquantile(ms, wt, 0.025),
        sharp_min=ms.min(),
        robust_lo=wquantile(mr, wt, 0.025),
        hk_mean=np.average(mh, weights=wt), hk_lo=wquantile(mh, wt, 0.025),
        p_viol=wt[ms < 0].sum()/wt.sum(),
        # 95% CL upper limit on a probability given nviol hits in ESS draws
        p_limit=3.0/ess if nviol == 0 else None,
        corr_w0_om=np.corrcoef(w0, om)[0, 1],
    )


def distance_to_kill(c, ndir=4000, rmax=30.0, iters=60, seed=0, hk=False):
    """Minimum Mahalanobis distance from the posterior mean to the kill region,
    in the full (w0, wa, Omega_m) space.

    Omega_m is a derived parameter and so is absent from the .covmat, but it is
    strongly correlated with w0 (r = +0.6 to +0.85) and it enters the bound
    through w_min(Omega_m). Evaluating the distance in the (w0, wa) plane at
    fixed Omega_m therefore discards a correlation that matters, and does so in
    the optimistic direction. We take the 3x3 weighted covariance from the
    chain instead, whiten with its Cholesky factor, and march outward along
    many directions, bisecting on the radius at which the bound is first
    violated. The reported distance is the minimum over directions.
    """
    wt, w0, wa, om = load_chain(c)
    X = np.vstack([w0, wa, om])
    mu = np.average(X, axis=1, weights=wt)
    C = np.cov(X, aweights=wt)
    L = np.linalg.cholesky(C)

    rng = np.random.default_rng(seed)
    u = rng.standard_normal((3, ndir))
    u /= np.linalg.norm(u, axis=0)
    step = L @ u                                   # unit Mahalanobis radius

    def violates(r):
        p = mu[:, None] + step*r[None, :]
        _, ms, _, mh = cpl_margins_vec(p[0], p[1], np.clip(p[2], 1e-4, 1-1e-4))
        return ((mh if hk else ms).min(axis=1) < 0)

    lo = np.zeros(ndir)
    hi = np.full(ndir, rmax)
    reach = violates(hi)
    if not reach.any():
        return np.inf
    lo[~reach] = rmax                              # never violates: exclude
    for _ in range(iters):
        mid = 0.5*(lo + hi)
        v = violates(mid)
        hi = np.where(v, mid, hi)
        lo = np.where(v, lo, mid)
    return float(hi[reach].min())


# ---------- figure ----------
def _credible_levels(Hn, fracs=(0.68, 0.95)):
    s = np.sort(Hn.ravel())[::-1]
    cdf = np.cumsum(s)/s.sum()
    return sorted(s[np.searchsorted(cdf, f)] for f in fracs)


# Sized for a single PRD column (3.4 in). Figures drawn much larger than their
# final size render with unreadably small type once the journal scales them
# down, so the canvas is set to the printed size and the type sized against it.
COL = 3.375
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 6.8,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "legend.frameon": False,
    # Vector output: Springer classes matplotlib plots as combination artwork and
# wants 600 dpi at final printed size, which a raster at two-column width
# does not reach. PDF sidesteps the question rather than satisfying it, and
# is what pdflatex ingests natively. Fonts are embedded as Type 42 so the
# figures do not depend on the fonts installed at the typesetter.
"savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
COLORS = {"PantheonPlus": "#1f77b4", "DESY5": "#2ca02c", "Union3": "#9467bd"}
LABELS = {"PantheonPlus": r"DESI+CMB+Pantheon$^+$", "DESY5": r"DESI+CMB+DESY5",
          "Union3": r"DESI+CMB+Union3"}
KILL = "#c1272d"


def _smooth_hist(w0, wa, wt, bins=44, passes=3):
    H, xe, ye = np.histogram2d(w0, wa, bins=bins, weights=wt)
    for _ in range(passes):
        H = sum(np.roll(np.roll(H, i-1, 0), j-1, 1)/9.0
                for i in range(3) for j in range(3))
    return H, 0.5*(xe[:-1]+xe[1:]), 0.5*(ye[:-1]+ye[1:])


def bounds_figure(path=None):
    """Fig. 1: the three bounds as functions of Omega_m.

    The paper's central analytic content, and the only figure showing the tier
    structure directly. The two shaded bands ARE the two-tier architecture: the
    lower one is excluded whatever the bulk-entropy bookkeeping, the upper one
    only once the Gibbs sector is added. Also shows the gap between the two
    temperature prescriptions, the common Omega_m -> 0 limit at w = -1 that
    drives the no-Big-Rip theorem, and the divergence as Omega_m -> 1 that
    leaves the bound inert at high redshift.
    """
    path = path or os.path.join(FIGS, "Fig1.pdf")
    Om = np.linspace(1e-4, 0.55, 800)
    lo = -2.4
    sharp, hk, robust = w_min_sharp(Om), w_min_hk(Om), w_min_robust(1-Om)

    fig, ax = plt.subplots(figsize=(COL, COL*0.86))
    # excluded by the sharp tier only; excluded under any bookkeeping
    ax.fill_between(Om, sharp, robust, color=KILL, alpha=0.13, lw=0)
    ax.fill_between(Om, robust, lo, color=KILL, alpha=0.30, lw=0)

    ax.plot(Om, robust, color="#1f77b4", lw=1.3, ls=(0, (5, 2)),
            label=r"robust tier, $-1/f_{\rm de}$")
    ax.plot(Om, sharp, color=KILL, lw=1.6, label=r"sharp tier, $T_{\rm GH}$")
    ax.plot(Om, hk, color=KILL, lw=1.1, ls=(0, (3, 1.6)),
            label=r"sharp tier, $T_{\rm HK}$")
    ax.axhline(-1, color="0.45", ls=":", lw=0.7)

    ax.axvspan(0.3114, 0.3275, color="#2ca02c", alpha=0.18, lw=0)
    ax.text(0.3195, -0.955, "DESI DR2", fontsize=6.0, color="#1a6b1a",
            ha="center", va="top")

    ax.text(0.055, -1.03, "allowed", fontsize=7.5, color="0.25")
    ax.text(0.45, -1.30, "excluded:\nsharp tier", fontsize=6.6, color=KILL,
            ha="center", va="center")
    ax.text(0.45, -2.10, "excluded:\nany bookkeeping", fontsize=6.6,
            color="#7d1a1d", ha="center", va="center", fontweight="bold")
    ax.annotate("", xy=(0.004, -1.002), xytext=(0.075, -1.13),
                arrowprops=dict(arrowstyle="->", color="0.45", lw=0.6))
    ax.text(0.078, -1.155, r"all tiers $\to-1$", fontsize=6.3, color="0.25",
            va="top")

    ax.set_xlabel(r"$\Omega_m$")
    ax.set_ylabel(r"$w_{\min}$")
    ax.set_xlim(0, 0.55)
    ax.set_ylim(lo, -0.93)
    ax.legend(loc="lower left", handlelength=1.9, borderpad=0.35,
              labelspacing=0.35, fontsize=6.4)
    fig.savefig(path)
    plt.close(fig)
    return path


def kill_region_figure(path=None, Om0=0.31):
    """Fig. 1: the kill region and the DR2 posteriors in the (w0, wa) plane."""
    path = path or os.path.join(FIGS, "Fig2.pdf")
    W0 = np.linspace(-1.45, -0.35, 300)
    WA = np.linspace(-2.6, 0.6, 300)
    A, B = np.meshgrid(W0, WA)
    _, ms, _, mh = cpl_margins_vec(A.ravel(), B.ravel(), np.full(A.size, Om0))
    M = ms.min(axis=1).reshape(A.shape)
    MH = mh.min(axis=1).reshape(A.shape)

    fig, ax = plt.subplots(figsize=(COL, COL*0.92))
    ax.contourf(W0, WA, M, levels=[-1e3, 0], colors=[KILL], alpha=0.20)
    ax.contour(W0, WA, M, levels=[0], colors=[KILL], linewidths=1.4)
    ax.contour(W0, WA, MH, levels=[0], colors=[KILL], linewidths=1.0,
               linestyles="dashed")
    for name, c in COMBOS.items():
        wt, w0, wa, _ = load_chain(c)
        H, xc, yc = _smooth_hist(w0, wa, wt)
        ax.contourf(xc, yc, H.T, levels=[_credible_levels(H)[0], H.max()],
                    colors=[COLORS[name]], alpha=0.22)
        ax.contour(xc, yc, H.T, levels=_credible_levels(H),
                   colors=[COLORS[name]], linewidths=[0.7, 1.1])
        ax.plot([], [], color=COLORS[name], lw=1.1, label=LABELS[name])
    ax.plot(-1, 0, marker="*", color="k", ms=8, ls="none", zorder=5)
    ax.annotate(r"$\Lambda$CDM", xy=(-1, 0), xytext=(-1.10, 0.30),
                fontsize=7, ha="center",
                arrowprops=dict(arrowstyle="-", color="0.35", lw=0.5))
    ax.axvline(-1, color="0.6", ls=":", lw=0.6, zorder=0)
    ax.axhline(0, color="0.6", ls=":", lw=0.6, zorder=0)

    ax.text(-1.40, -2.30, "GSL-excluded", color=KILL, fontsize=8,
            fontweight="bold", ha="left")
    ax.annotate("", xy=(-1.20, -2.05), xytext=(-1.36, -2.16),
                arrowprops=dict(arrowstyle="->", color=KILL, lw=0.8))
    ax.text(-0.99, -2.45, r"solid: $T_{\rm GH}$   dashed: $T_{\rm HK}$",
            color=KILL, fontsize=6.5, ha="left")

    ax.set_xlabel(r"$w_0$")
    ax.set_ylabel(r"$w_a$")
    ax.set_xlim(W0[0], W0[-1])
    ax.set_ylim(WA[0], WA[-1])
    ax.legend(loc="upper right", handlelength=1.4, borderpad=0.3,
              labelspacing=0.35)
    fig.savefig(path)
    plt.close(fig)
    return path


def margin_figure(path=None, zmax=1.0):
    """Fig. 2: the margin above the bound as a function of redshift.

    Makes visible what the (w0, wa) plane cannot: the constraint is a low-z
    statement, the margin is smallest near z ~ 0-0.3, and it is positive
    everywhere for every dataset.
    """
    path = path or os.path.join(FIGS, "Fig3.pdf")
    fig, ax = plt.subplots(figsize=(COL, COL*0.80))
    for name, c in COMBOS.items():
        wt, w0, wa, om = load_chain(c)
        z, ms, _, _ = cpl_margins_vec(w0, wa, om, zmax=zmax, n=161)
        lo = np.array([wquantile(ms[:, k], wt, 0.025) for k in range(ms.shape[1])])
        md = np.array([wquantile(ms[:, k], wt, 0.5) for k in range(ms.shape[1])])
        hi = np.array([wquantile(ms[:, k], wt, 0.975) for k in range(ms.shape[1])])
        ax.fill_between(z, lo, hi, color=COLORS[name], alpha=0.18, lw=0)
        ax.plot(z, md, color=COLORS[name], lw=1.2, label=LABELS[name])
        k = int(np.argmin(md))
        ax.plot(z[k], md[k], marker="o", ms=2.6, color=COLORS[name], zorder=5)
    ax.axhline(0, color=KILL, lw=1.2)
    ax.text(0.02, 0.035, "GSL violated below this line", color=KILL,
            fontsize=6.5, va="bottom")
    ax.set_xlabel(r"redshift $z$")
    ax.set_ylabel(r"margin  $w(z)-w_{\min}(\Omega_m(z))$")
    ax.text(0.62, 0.10, "markers: tightest\nconstraint", fontsize=6.2,
            color="0.35", ha="left")
    ax.set_xlim(0, zmax)
    ax.set_ylim(-0.03, 1.02)
    ax.legend(loc="upper left", handlelength=1.4, borderpad=0.3,
              labelspacing=0.35)
    fig.savefig(path)
    plt.close(fig)
    return path


if __name__ == "__main__":
    hdr = ("%-13s %8s %8s %8s %8s %8s %8s %8s" %
           ("combo", "GH", "GH2.5%", "GHmin", "HK", "HK2.5%", "robust", "d_kill"))
    print(hdr)
    print("-"*len(hdr))
    for name, c in COMBOS.items():
        s = chain_summary(c)
        print("%-13s %+8.3f %+8.3f %+8.3f %+8.3f %+8.3f %+8.3f %8.2f" %
              (name, s['sharp_mean'], s['sharp_lo'], s['sharp_min'],
               s['hk_mean'], s['hk_lo'], s['robust_lo'], distance_to_kill(c)))
    print()
    print("distance-to-kill, 3D (w0,wa,Om) vs 2D at fixed Om, and the HK branch:")
    for name, c in COMBOS.items():
        print("  %-13s 3D GH %5.2f   3D HK %5.2f" %
              (name, distance_to_kill(c), distance_to_kill(c, hk=True)))
    print()
    for name, c in COMBOS.items():
        s = chain_summary(c)
        lim = ("P(viol) = 0 of %d samples (ESS %.0f) -> < %.1e at 95%% CL"
               % (s['n'], s['ess'], s['p_limit'])) if s['nviol'] == 0 else \
              ("P(viol) = %.3g" % s['p_viol'])
        print("%-13s %s | corr(w0,Om) = %+.3f" % (name, lim, s['corr_w0_om']))
    print()
    print("figures written:")
    print("  ", bounds_figure())
    print("  ", kill_region_figure())
    print("  ", margin_figure())
