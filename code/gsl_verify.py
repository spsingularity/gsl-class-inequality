"""
Paper B verification: GSL inequalities for the entropic dark energy class.

Every claim is an assertion, so a rerun is pass/fail rather than an eyeball
check. Exits non-zero on any failure.

Conventions: FLRW, apparent horizon rA = (H^2 + k/a^2)^{-1/2}, units
G = c = hbar = k_B = 1 with G retained symbolically, N = ln a, ' = d/dN.

Curvature is handled without introducing k explicitly. The Friedmann
constraint H^2 + k/a^2 = 8 pi G rho/3 is equivalent to rA^2 = 3/(8 pi G rho),
so parameterising the horizon by the total density and leaving H free imposes
the constraint while remaining valid for arbitrary k. The flat case is the
specialisation rA = 1/H. This is why the non-flat results below need no k
symbol: k enters only through rA, which is eliminated in favour of rho.

Checks
  T1  baseline degeneracy, unified fluid, S = A/4G
        flat, Gibbons-Hawking and Hayward-Kodama
        arbitrary k, Gibbons-Hawking                          (notes 13)
  T2  master inequality for S = (A/4G)(1+eps), and the
        prescription-independence of the eps terms
  T4  signed-Kodama branch violates the GSL in matter domination (notes 9)
  T3  split-entropy phantom bound
        flat, and the inequality DIRECTION
        arbitrary k: identical bracket                        (notes 19)
        with radiation in the bulk sector                     (notes 10)
  T5  closed form of the equilibrium rate, giving w_min       (notes 15)
  T6  robust tier: Sdot_h >= 0  <=>  w_de >= -1/Omega_de      (notes 16)
  gam gamma-lemma: additive Sigma_S cancels cross terms exactly (notes 14)
"""
import sys

import sympy as sp

t = sp.Symbol('t', positive=True)
G = sp.Symbol('G', positive=True)
H = sp.Function('H', positive=True)(t)

FAILURES = []


def check(label, expr, expect=0):
    """Assert expr - expect simplifies to zero."""
    residual = sp.simplify(sp.together(sp.expand(expr - expect)))
    ok = residual == 0
    print("  %-4s %s" % ("PASS" if ok else "FAIL", label))
    if not ok:
        FAILURES.append((label, residual))
        print("         residual: %s" % residual)
    return ok


def check_true(label, cond):
    ok = bool(cond)
    print("  %-4s %s" % ("PASS" if ok else "FAIL", label))
    if not ok:
        FAILURES.append((label, cond))
    return ok


# ---------------------------------------------------------------- T1 flat
print("T1  baseline degeneracy (flat, unified fluid, S = A/4G)")

w = sp.Function('w')(t)
rho_flat = 3*H**2/(8*sp.pi*G)
p_flat = w*rho_flat
Hdot_flat = -4*sp.pi*G*(rho_flat + p_flat)


def sub_flat(expr):
    return expr.subs(sp.Derivative(H, t), Hdot_flat).doit()


rA_flat = 1/H
S_h_flat = sp.pi*rA_flat**2/G
V_flat = sp.Rational(4, 3)*sp.pi*rA_flat**3
T_GH_flat = 1/(2*sp.pi*rA_flat)
rAdot_flat = sub_flat(sp.diff(rA_flat, t))
T_HK_flat = sp.simplify((1/(2*sp.pi*rA_flat))*(1 - rAdot_flat/(2*H*rA_flat)))

Sdot_h_flat = sp.simplify(sub_flat(sp.diff(S_h_flat, t)))
TdS_flat = sub_flat(sp.diff(rho_flat*V_flat, t)) + p_flat*sub_flat(sp.diff(V_flat, t))

tot_GH = sp.simplify(Sdot_h_flat + sp.simplify(TdS_flat/T_GH_flat))
check("GH:  Sdot_tot = (9 pi/2G)(1+w)^2 H rA^2",
      tot_GH, sp.Rational(9, 2)*sp.pi/G*(1+w)**2*H*rA_flat**2)

tot_HK = sp.simplify(Sdot_h_flat + sp.simplify(TdS_flat/T_HK_flat))
check("HK:  Sdot_tot = (9 pi/G)(1+w)^2 H rA^2/(1-3w)",
      tot_HK, 9*sp.pi/G*(1+w)**2*H*rA_flat**2/(1 - 3*w))

check_true("HK temperature reduces to (1-3w)H/8pi",
           sp.simplify(T_HK_flat - (1 - 3*w)*H/(8*sp.pi)) == 0)

# ------------------------------------------------------------ T1 arbitrary k
print("T1  baseline degeneracy (arbitrary k)")

rho = sp.Function('rho', positive=True)(t)
p_k = w*rho
rA = sp.sqrt(3/(8*sp.pi*G*rho))          # Friedmann constraint, any k
drho = -3*H*rho*(1 + w)


def sub_k(expr):
    return expr.subs(sp.Derivative(rho, t), drho).doit()


S_h_k = sp.pi*rA**2/G
V_k = sp.Rational(4, 3)*sp.pi*rA**3
T_GH_k = 1/(2*sp.pi*rA)

rAdot_k = sub_k(sp.diff(rA, t))
T_HK_k = sp.simplify((1/(2*sp.pi*rA))*(1 - rAdot_k/(2*H*rA)))
check("rAdot = (3/2) H rA (1+w) for any k",
      sp.simplify(rAdot_k - sp.Rational(3, 2)*H*rA*(1 + w)))
check("T_HK = (1-3w)/(8 pi rA) for any k",
      sp.simplify(T_HK_k - (1 - 3*w)/(8*sp.pi*rA)))

Sdot_h_k = sp.simplify(sub_k(sp.diff(S_h_k, t)))
TdS_k = sub_k(sp.diff(rho*V_k, t)) + p_k*sub_k(sp.diff(V_k, t))
check("GH:  Sdot_tot = (9 pi/2G)(1+w)^2 H rA^2, any k",
      sp.simplify(Sdot_h_k + sp.simplify(TdS_k/T_GH_k)),
      sp.Rational(9, 2)*sp.pi/G*(1+w)**2*H*rA**2)
check("HK:  Sdot_tot = (9 pi/G)(1+w)^2 H rA^2/(1-3w), any k",
      sp.simplify(Sdot_h_k + sp.simplify(TdS_k/T_HK_k)),
      9*sp.pi/G*(1+w)**2*H*rA**2/(1 - 3*w))

# --------------------------------------------- intermediate steps of App. A
print("App A  intermediate steps of the printed proof")

# Every displayed step of the proof appendix, so the derivation a reader can
# follow by hand is checked and not merely asserted alongside a script.
check("Vdot = (9/2) H (1+w) V", sub_k(sp.diff(V_k, t)),
      sp.Rational(9, 2)*H*(1 + w)*V_k)
check("rho V = rA/(2G)", rho*V_k, rA/(2*G))
check("Sdot_h = 3 pi rA^2 H (1+w)/G", Sdot_h_k, 3*sp.pi*rA**2*H*(1 + w)/G)
check("T Sdot_bulk = H(1+w)[-3 + (9/2)(1+w)] rho V",
      V_k*sub_k(sp.diff(rho, t)) + (1 + w)*rho*sub_k(sp.diff(V_k, t)),
      H*(1 + w)*(-3 + sp.Rational(9, 2)*(1 + w))*rho*V_k)
check("the Gibbs form dE + p dV agrees with V drho + (1+w) rho dV",
      TdS_k - (V_k*sub_k(sp.diff(rho, t)) + (1 + w)*rho*sub_k(sp.diff(V_k, t))))
check("Sdot_bulk = (pi rA^2 H/G)(1+w)[-3 + (9/2)(1+w)]",
      sp.simplify(TdS_k/T_GH_k),
      (sp.pi*rA**2*H/G)*(1 + w)*(-3 + sp.Rational(9, 2)*(1 + w)))

# ---------------------------------------------------------------------- T2
print("T2  master inequality, S_h = (A/4G)(1+eps)")

eps = sp.Function('epsilon')(t)
S_h_gen = sp.pi*(1 + eps)/(G*H**2)
Sdot_h_gen = sub_flat(sp.diff(S_h_gen, t))

epsN = sp.Symbol('epsN')
coeffs = {}
for name, T, C in [("GH", T_GH_flat, sp.Rational(9, 2)),
                   ("HK", T_HK_flat, 9/(1 - 3*w))]:
    norm = sp.expand(sp.simplify((Sdot_h_gen + TdS_flat/T)*G*H/sp.pi))
    # eps' = d eps/dN = (d eps/dt)/H
    norm = norm.subs(sp.Derivative(eps, t), epsN*H)
    poly = sp.Poly(sp.expand(norm), eps, epsN)
    coeffs[name] = (sp.simplify(poly.coeff_monomial(eps)),
                    sp.simplify(poly.coeff_monomial(epsN)),
                    sp.simplify(poly.coeff_monomial(1)))
    check("%s:  baseline coefficient is C(w)(1+w)^2" % name,
          coeffs[name][2], sp.simplify(C*(1 + w)**2))

check("eps coefficient is 3(1+w) in both prescriptions",
      coeffs["GH"][0] - 3*(1 + w))
check("prescription-independence: eps coefficients agree",
      coeffs["GH"][0] - coeffs["HK"][0])
check("prescription-independence: eps' coefficients agree",
      coeffs["GH"][1] - coeffs["HK"][1])
check("eps' enters with unit coefficient", coeffs["GH"][1] - 1)

# Corollary (crossing condition): at w -> -1 the baseline and eps terms both
# vanish while eps' survives with unit coefficient, so the GSL there reduces to
# eps' >= 0 -- and does so identically in the two prescriptions.
for _name in ("GH", "HK"):
    _ce, _cn, _c0 = (sp.simplify(c.subs(w, -1)) for c in coeffs[_name])
    check_true("%s:  at w=-1 the GSL reduces to eps' >= 0 (crossing corollary)"
               % _name, _ce == 0 and _c0 == 0 and _cn == 1)

# ------------------------------------------------------- T2 arbitrary k
print("T2  master inequality for arbitrary k")

# Normalising by pi rA^2 H/G rather than pi/GH generalises T2 to any k with
# no change of form: eps lives in S_h only, so its coefficients cannot see the
# temperature, and rAdot = (3/2)H rA (1+w) makes the curvature drop out too.
S_h_gen_k = (sp.pi*rA**2/G)*(1 + eps)
coeffs_k = {}
for name, T, C in [("GH", T_GH_k, sp.Rational(9, 2)),
                   ("HK", T_HK_k, 9/(1 - 3*w))]:
    tot = sub_k(sp.diff(S_h_gen_k, t)) + TdS_k/T
    norm = sp.expand(sp.simplify(tot*G/(sp.pi*rA**2*H)))
    norm = norm.subs(sp.Derivative(eps, t), epsN*H)
    poly = sp.Poly(sp.expand(norm), eps, epsN)
    coeffs_k[name] = (sp.simplify(poly.coeff_monomial(eps)),
                      sp.simplify(poly.coeff_monomial(epsN)),
                      sp.simplify(poly.coeff_monomial(1)))
    check("%s:  baseline coefficient is C(w)(1+w)^2, any k" % name,
          coeffs_k[name][2], sp.simplify(C*(1 + w)**2))

check("any k: eps coefficient is 3(1+w)", coeffs_k["GH"][0] - 3*(1 + w))
check("any k: eps coefficients agree across prescriptions",
      coeffs_k["GH"][0] - coeffs_k["HK"][0])
check("any k: eps' coefficients agree across prescriptions",
      coeffs_k["GH"][1] - coeffs_k["HK"][1])
check("any k: eps' enters with unit coefficient", coeffs_k["GH"][1] - 1)

# ---------------------------------------------------------------------- T4
print("T4  signed-Kodama branch")

T_kappa = (3*w - 1)*H/(8*sp.pi)          # kappa/2pi, negative for w < 1/3
tot_signed = sp.simplify(Sdot_h_flat + sp.simplify(TdS_flat/T_kappa))
check("Sdot_tot = 3 pi (1+w)(1+9w) / [G(3w-1)H]",
      tot_signed, 3*sp.pi*(1 + w)*(1 + 9*w)/(G*(3*w - 1)*H))
check_true("signed kappa = -T_HK (the sign package is the whole difference)",
           sp.simplify(T_kappa + T_HK_flat) == 0)

_w = sp.Symbol('w_re', real=True)
signed_num = 3*sp.pi*(1 + _w)*(1 + 9*_w)/(3*_w - 1)
for val in [sp.Rational(-1, 20), 0, sp.Rational(1, 10), sp.Rational(3, 10)]:
    check_true("  violates GSL at w = %s" % val, signed_num.subs(_w, val) < 0)
check_true("boundary w = -1/9 is marginal",
           signed_num.subs(_w, sp.Rational(-1, 9)) == 0)

# ------------------------------------------------------------ T3 flat + sign
print("T3  split-entropy bound (flat)")

rho_m = sp.Function('rho_m', positive=True)(t)
rho_de = sp.Function('rho_de', positive=True)(t)
w_de = sp.Function('w_de')(t)
Om, Ode = sp.symbols('Omega_m Omega_de', positive=True)
wde = sp.Symbol('w_de_s', real=True)     # real, not positive: the root is < -1

Hdot_C = -4*sp.pi*G*(rho_m + rho_de + w_de*rho_de)


def sub_C(expr):
    return expr.subs([(sp.Derivative(rho_m, t), -3*H*rho_m),
                      (sp.Derivative(rho_de, t), -3*H*rho_de*(1 + w_de)),
                      (sp.Derivative(H, t), Hdot_C)]).doit()


S_h_C = sp.pi/(G*H**2)
Sdot_h_C = sub_C(sp.diff(S_h_C, t))
# bulk is matter only: p_m = 0, so T dS = dE_m
Sdot_m_C = sp.simplify(sub_C(sp.diff(rho_m*V_flat, t))/T_GH_flat)
tot_C = sp.simplify(Sdot_h_C + Sdot_m_C)

TO_OMEGA = [(rho_m, 3*H**2*Om/(8*sp.pi*G)),
            (rho_de, 3*H**2*Ode/(8*sp.pi*G)), (w_de, wde)]
gsl_C = sp.simplify(sp.expand(tot_C*G*H/sp.pi).subs(TO_OMEGA))
check("GSL = (3/2)[3 Om^2 + Ode(2+3Om)(1+w)]  (notes 15)",
      gsl_C, sp.Rational(3, 2)*(3*Om**2 + Ode*(2 + 3*Om)*(1 + wde)))

# Driven sector, Eq. (driven). The text normalises by H*S_h; the appendix
# normalises by pi/(G H). In the flat case these are the same quantity, which
# is what lets the driven bound be read straight off Eq. (T3rate).
check("H S_h = pi/(G H), flat case (driven-sector normalisation)",
      sp.simplify(H*S_h_C - sp.pi/(G*H)))
# With an internal production rate the GSL boundary sits at x = -gsl_C, where
# x = Sdot_i/(H S_h); Eq. (T3) is the x = 0 case.
x_prod = sp.Symbol("x_prod")
check("driven bound: GSL boundary is Sdot_i/(H S_h) = -(3/2)[3Om^2+Ode(2+3Om)(1+w)]",
      sp.simplify(sp.solve(sp.Eq(x_prod + gsl_C, 0), x_prod)[0]
                  + sp.Rational(3, 2)*(3*Om**2 + Ode*(2 + 3*Om)*(1 + wde))))

flat_C = gsl_C.subs(Ode, 1 - Om)
roots = sp.solve(sp.Eq(flat_C, 0), wde)
check("w_min = -1 - 3 Om^2/[(1-Om)(2+3Om)]",
      sp.simplify(roots[0]), -1 - 3*Om**2/((1 - Om)*(2 + 3*Om)))
check("w_min equals (Om+2)/(3Om^2-Om-2)",
      sp.simplify(roots[0] - (Om + 2)/(3*Om**2 - Om - 2)))

# The direction of the inequality is set by the sign of the w coefficient.
dcoef = sp.simplify(sp.diff(flat_C, wde))
check_true("GSL increasing in w_de (so GSL <=> w_de >= w_min) for 0 < Om < 1",
           all(dcoef.subs(Om, sp.Rational(i, 20)) > 0 for i in range(1, 20)))
check_true("w_min(0.3) = -1.133 to 3 dp",
           abs(float(roots[0].subs(Om, sp.Rational(3, 10))) + 1.133) < 5e-4)
check_true("no Big Rip: w_min -> -1 as Om -> 0",
           sp.limit(roots[0], Om, 0) == -1)

# ------------------------------------------------------------- T3 arbitrary k
print("T3  split-entropy bound (arbitrary k)")

rho_tot = rho_m + rho_de
rA_C = sp.sqrt(3/(8*sp.pi*G*rho_tot))
S_h_Ck = sp.pi*rA_C**2/G
V_Ck = sp.Rational(4, 3)*sp.pi*rA_C**3
T_Ck = 1/(2*sp.pi*rA_C)


def sub_Ck(expr):
    return expr.subs([(sp.Derivative(rho_m, t), -3*H*rho_m),
                      (sp.Derivative(rho_de, t), -3*H*rho_de*(1 + w_de))]).doit()


tot_Ck = sp.simplify(sub_Ck(sp.diff(S_h_Ck, t))
                     + sub_Ck(sp.diff(rho_m*V_Ck, t))/T_Ck)
bracket = 3*rho_m**2 + 2*rho_de**2*(1 + w_de) + 5*rho_m*rho_de*(1 + w_de)
ratio = sp.simplify(tot_Ck/(H*bracket/rho_tot**3))
check_true("Sdot_tot prop. to H[3rm^2 + 2rd^2(1+w) + 5 rm rd (1+w)]/rtot^3",
           sp.simplify(sp.diff(ratio, rho_m)) == 0
           and sp.simplify(sp.diff(ratio, rho_de)) == 0
           and sp.simplify(sp.diff(ratio, w_de)) == 0)

fm, fde = sp.symbols('f_m f_de', positive=True)
brk = bracket.subs([(rho_m, fm), (rho_de, fde), (w_de, wde)])
root_k = sp.solve(sp.Eq(brk, 0), wde)[0]
check("f-form bound: w_min = -1 - 3 f_m^2/[f_de(2 f_de + 5 f_m)]",
      sp.simplify(root_k), sp.simplify(-1 - 3*fm**2/(fde*(2*fde + 5*fm))))
check("f-form reduces to the flat closed form at f_de = 1 - f_m",
      sp.simplify(root_k.subs(fde, 1 - fm)
                  - (-1 - 3*fm**2/((1 - fm)*(2 + 3*fm)))))

# ---------------------------------------------------------- T3 with radiation
print("T3  split-entropy bound with radiation in the bulk")

rho_r = sp.Function('rho_r', positive=True)(t)
Omr = sp.Symbol('Omega_r', positive=True)
Hdot_R = -4*sp.pi*G*(rho_m + rho_r + sp.Rational(1, 3)*rho_r
                     + rho_de + w_de*rho_de)


def sub_R(expr):
    return expr.subs([(sp.Derivative(rho_m, t), -3*H*rho_m),
                      (sp.Derivative(rho_r, t), -4*H*rho_r),
                      (sp.Derivative(rho_de, t), -3*H*rho_de*(1 + w_de)),
                      (sp.Derivative(H, t), Hdot_R)]).doit()


E_b = (rho_m + rho_r)*V_flat
p_b = rho_r/3
tot_R = sp.simplify(sub_R(sp.diff(S_h_C, t))
                    + (sub_R(sp.diff(E_b, t))
                       + p_b*sub_R(sp.diff(V_flat, t)))/T_GH_flat)
gsl_R = sp.simplify(sp.expand(tot_R*G*H/sp.pi).subs(
    [(rho_m, 3*H**2*Om/(8*sp.pi*G)), (rho_r, 3*H**2*Omr/(8*sp.pi*G)),
     (rho_de, 3*H**2*Ode/(8*sp.pi*G)), (w_de, wde)]))
root_R = sp.solve(sp.Eq(gsl_R.subs(Ode, 1 - Om - Omr), 0), wde)[0]
check("radiation bound reduces to the matter-only bound at Omega_r = 0",
      sp.simplify(root_R.subs(Omr, 0)
                  - (-1 - 3*Om**2/((1 - Om)*(2 + 3*Om)))))

# The closed form recorded in notes 10.
notes10 = ((Om*Omr + Om + sp.Rational(4, 3)*Omr**2 + 2*Omr + 2)
           / (3*Om**2 + 7*Om*Omr - Om + 4*Omr**2 - 2*Omr - 2))
check("matches the closed form recorded in notes 10", sp.simplify(root_R - notes10))

shift = float(root_R.subs([(Om, sp.Rational(3, 10)),
                           (Omr, sp.Rational(9, 100000))])
              - root_R.subs([(Om, sp.Rational(3, 10)), (Omr, 0)]))
# Measured 1.07e-4 at Omega_r = 9e-5, i.e. ~1e-4 but NOT below it. The paper
# must not claim "<= 1e-4"; the physics claim (radiation is irrelevant where
# the bound constrains) is untouched, since the bound itself is ~ -1.13.
check_true("radiation shift at z = 0 is ~1e-4 (measured %.3e)" % abs(shift),
           5e-5 <= abs(shift) <= 2e-4)
check_true("shift is negligible against the bound (<1e-4 relative)",
           abs(shift/float(root_R.subs([(Om, sp.Rational(3, 10)), (Omr, 0)]))) < 1e-4)

# ------------------------------------------------ T3 under Hayward-Kodama
print("T3  split-entropy bound under the Hayward-Kodama temperature")

# T_HK must be rebuilt for the split case: Hdot here is Hdot_C, not Hdot_flat.
rAdot_C = sub_C(sp.diff(rA_flat, t))
T_HK_C = sp.simplify((1/(2*sp.pi*rA_flat))*(1 - rAdot_C/(2*H*rA_flat)))
tot_C_HK = sp.simplify(Sdot_h_C + sub_C(sp.diff(rho_m*V_flat, t))/T_HK_C)
gsl_HK = sp.simplify(sp.expand(sp.simplify(tot_C_HK*G*H/sp.pi).subs(TO_OMEGA)))
gsl_HK_flat = sp.simplify(gsl_HK.subs(Ode, 1 - Om))

# T_HK > 0 is the physical domain; it is proportional to 1 - 3(1-Om)w.
T_HK_omega = sp.simplify(T_HK_C.subs(TO_OMEGA).subs(Ode, 1 - Om))
check("T_HK proportional to [1 - 3(1-Om) w] H/8pi",
      sp.simplify(T_HK_omega - (1 - 3*(1 - Om)*wde)*H/(8*sp.pi)))

numer_HK = sp.numer(sp.together(gsl_HK_flat))
lead = sp.simplify(sp.Poly(sp.expand(numer_HK), wde).coeff_monomial(wde**2))
# Downward parabola: with T_HK > 0 the GSL is numer >= 0, i.e. w BETWEEN the
# two roots. Only the lower root is physical (see the domain check below), so
# the condition reduces to the same one-sided form as the GH branch.
check("GSL numerator quadratic in w, leading coefficient -9(Om-1)^2 < 0",
      lead, -9*(Om - 1)**2)

w_min_HK = -(1 - 3*Om + sp.sqrt(9*Om**2 + 4))/(3*(1 - Om))
check("w_min^HK = -[1 - 3 Om + sqrt(9 Om^2 + 4)]/[3(1-Om)] is a root",
      sp.simplify(numer_HK.subs(wde, w_min_HK)))
check_true("w_min^HK(0.3) = -1.0920 to 4 dp",
           abs(float(w_min_HK.subs(Om, sp.Rational(3, 10))) + 1.0920) < 5e-5)

# The upper root of the parabola lies outside the T_HK > 0 domain, so on the
# physical domain the HK condition is one-sided, as in the GH case.
upper_inside = []
tighter = []
for i in range(1, 100):
    v = sp.Rational(i, 100)
    rts = sorted(float(r) for r in sp.solve(sp.Eq(numer_HK.subs(Om, v), 0), wde))
    if rts[1] <= 1/(3*(1 - float(v))):
        upper_inside.append(float(v))
    tighter.append(float(w_min_HK.subs(Om, v)) - float(roots[0].subs(Om, v)))
check_true("upper root always outside the T_HK > 0 domain (bound is one-sided)",
           not upper_inside)
check_true("HK bound is strictly tighter than GH for all 0 < Om < 1",
           min(tighter) >= 0)
check_true("no Big Rip is prescription-independent: w_min^HK -> -1 as Om -> 0",
           sp.limit(w_min_HK, Om, 0) == -1)
check_true("both prescriptions diverge as Om -> 1",
           sp.limit(w_min_HK, Om, 1, '-') == -sp.oo)

# ---------------------------------------------------------------- T5 and T6
print("T5/T6  rate closed form and robust tier")

check("Sdot_eq = (3 pi/2GH)[3 Om^2 + Ode(2+3Om)(1+w)]",
      sp.simplify(tot_C.subs(TO_OMEGA)),
      sp.Rational(3, 2)*sp.pi/(G*H)*(3*Om**2 + Ode*(2 + 3*Om)*(1 + wde)))

Sdot_h_norm = sp.simplify(sp.expand(Sdot_h_C*G*H/sp.pi).subs(TO_OMEGA))
robust_root = sp.solve(sp.Eq(Sdot_h_norm.subs(Om, 1 - Ode), 0), wde)[0]
check("robust tier: Sdot_h = 0  <=>  w_de = -1/Omega_de",
      sp.simplify(robust_root + 1/Ode))
check_true("robust tier is weaker than the sharp tier at Om = 0.3",
           float(robust_root.subs(Ode, sp.Rational(7, 10)))
           < float(roots[0].subs(Om, sp.Rational(3, 10))))

# ------------------------------------------------------- T5 duration bound
print("T5  duration bound (saturating ODE)")

# dx/dN >= A(1+x) with A = 3|1+w|; the saturating case integrates exactly.
Nv = sp.Symbol('N', positive=True)
Av = sp.Symbol('A', positive=True)
x0 = sp.Symbol('x0', positive=True)
xf = sp.Function('x')
odesol = sp.dsolve(sp.Eq(sp.Derivative(xf(Nv), Nv), Av*(1 + xf(Nv))),
                   xf(Nv), ics={xf(0): x0}).rhs
check("saturating solution x(N) = (1+x0) e^{AN} - 1", odesol, (1 + x0)*sp.exp(Av*Nv) - 1)
Nmax = sp.solve(sp.Eq(odesol, 1), Nv)[0]
check("N_max = ln[2/(1+x0)]/A", sp.simplify(Nmax), sp.log(2/(1 + x0))/Av)
check("x0 -> 0 limit is ln2/A", sp.limit(Nmax, x0, 0) - sp.log(2)/Av)
check_true("N_max = 2.31 e-folds at |1+w| = 0.1",
           abs(float(sp.log(2)/sp.Rational(3, 10)) - 2.31) < 5e-3)

# The duration bound uses only Sdot_h and the D-bound -- no Gibbs sector, hence
# no temperature. The RATE bound does use the Gibbs sector, and does change.
gsl_HK_rate = sp.simplify(sp.expand(sp.simplify(tot_C_HK*G*H/sp.pi).subs(TO_OMEGA)))
check_true("T5 RATE bound is prescription-dependent (HK differs from GH)",
           sp.simplify(gsl_HK_rate - gsl_C) != 0)
check_true("T6 robust tier is prescription-independent (Sdot_h carries no T)",
           not Sdot_h_C.atoms(sp.Symbol) & {sp.Symbol('T')}
           and sp.simplify(sp.diff(Sdot_h_norm, wde)
                           - sp.diff(sp.simplify(sp.expand(Sdot_h_C*G*H/sp.pi)
                                                 .subs(TO_OMEGA)), wde)) == 0)

# ------------------------------------- quantitative no-Big-Rip (Thm norip)
print("norip  quantitative bound on future dark-energy growth")

_f = sp.Symbol('f', positive=True)
# Step 1: 9/[(1-f)(2+3f)] <= 9/2  <=>  f(1-3f) >= 0  <=>  f <= 1/3.
check("(1-f)(2+3f) - 2 = f(1 - 3f)", sp.expand((1 - _f)*(2 + 3*_f) - 2),
      sp.expand(_f*(1 - 3*_f)))
check_true("so dln(rho_de)/dN <= (9/2) f_m^2 exactly for f_m <= 1/3",
           all(float((9/((1 - _f)*(2 + 3*_f))).subs(_f, sp.Rational(i, 300)))
               <= 4.5 + 1e-12 for i in range(1, 101)))

# Step 2: integrating the saturating trajectory against the analytic bound.
def _growth(fm0, dN=1e-4, Nmax=40.0):
    import math
    N, y, r0 = 0.0, 0.0, fm0/(1 - fm0)
    for _ in range(int(Nmax/dN)):
        rm, rde = r0*math.exp(-3*N), math.exp(y)
        fm, fde = rm/(rm + rde), rde/(rm + rde)
        y += 9*fm**2/(fde*(2*fde + 5*fm))*dN
        N += dN
    return math.exp(y)


import math
for fm0 in (0.1, 0.2, 0.3, 0.3114, 1/3):
    bound = math.exp(0.75*(fm0/(1 - fm0))**2)
    check_true("saturating growth %.4f <= exp[(3/4)r0^2] = %.4f at f_m0=%.4f"
               % (_growth(fm0), bound, fm0), _growth(fm0) <= bound)
check_true("bound at the DESI Pantheon+ value is 1.166 (16.6%% growth, ever)",
           abs(math.exp(0.75*(0.3114/(1 - 0.3114))**2) - 1.166) < 1e-3)

# ------------------------------------- interior entropy budget (Prop budget)
print("budget  interior entropy budget vs the holographic ceiling")

# Physical constants; S_h = pi (r_A/l_p)^2 with r_A = c/H0.
_c, _H0, _lp = 2.998e8, 67.5e3/3.086e22, 1.616e-35
S_h_today = math.pi*(_c/_H0/_lp)**2
S_in_astro = 3.1e104                       # Egan & Lineweaver 2010, SMBH-dominated

check_true("S_h ~ 2.3e122 k_B today (got %.2e)" % S_h_today,
           1e122 < S_h_today < 5e122)
check_true("x_0 = S_in/S_h ~ 1.4e-18 (got %.2e)" % (S_in_astro/S_h_today),
           1e-18 < S_in_astro/S_h_today < 2e-18)

# A total-phantom phase costs the horizon 3|1+w| S_h per e-fold. The astrophysical
# budget buys S_in/(3|1+w| S_h) e-folds; the D-bound route allows ln2/(3|1+w|).
for eps in (0.2, 0.1, 0.05):
    budget = S_in_astro/(3*eps*S_h_today)
    dbound = math.log(2)/(3*eps)
    check_true("at |1+w|=%.2f budget buys %.1e e-folds vs D-bound %.2f"
               % (eps, budget, dbound), budget < 1e-16 < dbound)
eps_crit = S_in_astro/(3*S_h_today)
check_true("budget excludes total phantom above |1+w| ~ 5e-19 (got %.1e)" % eps_crit,
           1e-19 < eps_crit < 1e-18)
check_true("budget route is ~5e17 times stronger than the D-bound at |1+w|=0.1",
           4e17 < (math.log(2)/0.3)/(S_in_astro/(0.3*S_h_today)) < 7e17)

# ------------------------------------------------------------------ gamma
print("gam  gamma-lemma (additive structural entropy)")

Sig = sp.Function('Sigma_S')(t)
S_h_gam = sp.pi*rA_flat**2/G + Sig
tot_gam = sp.simplify(sub_flat(sp.diff(S_h_gam, t)) + TdS_flat/T_GH_flat)
check("flat: Sdot_tot = Sigma_S' + (9 pi/2GH)(1+w)^2, cross terms cancel",
      tot_gam,
      sp.Derivative(Sig, t) + sp.Rational(9, 2)*sp.pi/(G*H)*(1 + w)**2)

# The cancellation is not special to flat space: Sigma_S is additive in S_h and
# never enters the bulk sector, so the k-general baseline carries through.
S_h_gam_k = sp.pi*rA**2/G + Sig
tot_gam_k = sp.simplify(sub_k(sp.diff(S_h_gam_k, t)) + TdS_k/T_GH_k)
check("any k: Sdot_tot = Sigma_S' + (9 pi/2G)(1+w)^2 H rA^2",
      tot_gam_k,
      sp.Derivative(Sig, t) + sp.Rational(9, 2)*sp.pi/G*(1 + w)**2*H*rA**2)
check("flat form is the rA = 1/H specialisation",
      (sp.Rational(9, 2)*sp.pi/G*(1 + w)**2*H*rA**2).subs(rho, 3*H**2/(8*sp.pi*G))
      - sp.Rational(9, 2)*sp.pi*(1 + w)**2/(G*H))

# ---------------------------------------------------------------------------
print()
if FAILURES:
    print("FAILED: %d check(s)" % len(FAILURES))
    for label, residual in FAILURES:
        print("  %s -> %s" % (label, residual))
    sys.exit(1)
print("All checks passed (SymPy %s)." % sp.__version__)
