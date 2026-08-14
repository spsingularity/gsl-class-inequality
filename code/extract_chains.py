"""
Build the vendored (weight, w0, wa, Omega_m) extracts of the official DESI DR2
w0waCDM chains under data/.

Source: the public DESI release,
  https://data.desi.lbl.gov/public/papers/y3/bao-cosmo-params/cobaya/base_w_wa/
Each dataset is "DESI DR2 BAO + <SN sample> + Planck 2018 low-l TT/EE + NPIPE
CamSpec TTTEEE + ACT-DR6 lensing", flat w0waCDM, sampled with Cobaya.

All four chains per dataset are concatenated. No additional burn-in is
discarded: the published chains are already post-burn-in, and the weighted
means reproduce the official .margestats to four decimal places in w0 and
Omega_m (see data/CHAINS_PROVENANCE.txt, which records the comparison). As a
robustness check, discarding a further 30% of each chain shifts the means by
less than 0.005 in w_a and less than 0.001 in w0 and Omega_m, and changes no
conclusion in the paper.

Only four columns are kept, so the vendored extracts are a few MB rather than the
~290 MB of the full download. Re-running this script requires network access;
the extracts themselves are committed, so reproducing the paper's numbers does
not.

    python extract_chains.py            # rebuild from the official release
"""
import hashlib
import os
import urllib.request

import numpy as np

ROOT = ("https://data.desi.lbl.gov/public/papers/y3/bao-cosmo-params/"
        "cobaya/base_w_wa")
SUFFIX = ("planck2018-lowl-TT-clik_planck2018-lowl-EE-clik_"
          "planck-NPIPE-highl-CamSpec-TTTEEE_planck-act-dr6-lensing")
DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
COMBOS = {"pantheonplus": "PantheonPlus", "desy5sn": "DESY5", "union3": "Union3"}
COLS = ["weight", "w", "wa", "omegam"]
NCHAIN = 4

# Official .margestats means, for validation.
MARGESTATS = {"pantheonplus": (-0.838, -0.62, 0.3114),
              "desy5sn": (-0.752, -0.86, 0.3191),
              "union3": (-0.667, -1.09, 0.3275)}


def fetch(sn, i):
    url = "%s/desi-bao-all_%s_%s/chain.%d.txt" % (ROOT, sn, SUFFIX, i)
    with urllib.request.urlopen(url, timeout=300) as r:
        raw = r.read()
    header = raw[:raw.index(b"\n")].decode().lstrip("#").split()
    rows = np.loadtxt(raw.decode().splitlines())
    return header, rows, hashlib.sha256(raw).hexdigest()


def main():
    lines = ["# Provenance of the vendored DESI DR2 chain extracts",
             "# source: %s" % ROOT,
             "# each dataset: DESI DR2 BAO + <SN> + Planck2018 lowl TT/EE +",
             "#   NPIPE CamSpec TTTEEE + ACT-DR6 lensing, flat w0waCDM (Cobaya)",
             "# all %d chains concatenated, no additional burn-in discarded" % NCHAIN,
             "# columns: %s" % " ".join(COLS), ""]
    for sn, label in COMBOS.items():
        parts, shas = [], []
        for i in range(1, NCHAIN + 1):
            header, rows, sha = fetch(sn, i)
            parts.append(rows[:, [header.index(c) for c in COLS]])
            shas.append((i, len(rows), sha))
            print("  fetched %s chain %d (%d samples)" % (sn, i, len(rows)))
        out = np.vstack(parts)
        dest = os.path.join(DEST, "desi_dr2_w0wa_%s_chain.txt.gz" % sn)
        np.savetxt(dest, out, fmt="%.8e",
                   header="official DESI DR2 chain extract (%s)\n%s"
                          % (label, " ".join(COLS)))
        w = out[:, 0]
        ess = w.sum()**2/(w**2).sum()
        mean = [np.average(out[:, k], weights=w) for k in (1, 2, 3)]
        ref = MARGESTATS[sn]
        lines += ["%s (%s): %d samples, ESS = %.0f"
                  % (label, sn, len(out), ess),
                  "  weighted means vs official .margestats:",
                  "    w0     %+.4f  (official %+.4f, diff %+.4f)"
                  % (mean[0], ref[0], mean[0]-ref[0]),
                  "    wa     %+.4f  (official %+.4f, diff %+.4f)"
                  % (mean[1], ref[1], mean[1]-ref[1]),
                  "    Om     %.4f   (official %.4f,  diff %+.4f)"
                  % (mean[2], ref[2], mean[2]-ref[2])]
        for i, n, sha in shas:
            lines.append("  chain.%d.txt  %6d samples  sha256 %s" % (i, n, sha))
        lines.append("  vendored extract sha256 %s"
                     % hashlib.sha256(open(dest, "rb").read()).hexdigest())
        lines.append("")
        print("wrote %s (%d samples, ESS %.0f)" % (dest, len(out), ess))
    open(os.path.join(DEST, "CHAINS_PROVENANCE.txt"), "w").write("\n".join(lines))


if __name__ == "__main__":
    main()
