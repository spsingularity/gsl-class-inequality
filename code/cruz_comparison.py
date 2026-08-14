"""Lemma 1 against the selection criterion of arXiv:2608.10495.

Cruz, Cruz, Saavedra and Saridakis derive a GSL bound on the horizon-entropy
exponent k (S_A ~ A^k) and conclude at their Eq. (46) that the
Bekenstein-Hawking value k=1 fails for phantom.  Lemma 1 of this paper says the
GSL holds identically at k=1, phantom included.  The two statements look
incompatible, so this script locates the divergence rather than asserting one
side.

Their framework is rebuilt below from their own displayed equations -- numbers
in comments are theirs -- so the comparison does not presuppose our derivation.
Units G=1 throughout, matching their 8*pi*rho = 3 f(H).

Result: no contradiction.  Their Eq. (35) with the fluid held at the horizon
temperature reproduces Lemma 1 exactly, in BOTH temperature prescriptions.
Their phantom exclusion is produced entirely by Eq. (30), the independent fluid
temperature T_eff = T_0 a^{-3w}.  With T_eff = T_A the horizon and fluid terms
carry the same power of the horizon area for every k and every w, so the
exponent comparison that yields their bound has no analogue and no constraint
on k survives.  Their criterion constrains the fluid temperature model, not the
horizon entropy.
"""
import sys

import sympy as sp

t = sp.symbols('t', positive=True)
w = sp.symbols('omega', real=True)          # constant EoS, as in their Sec. III
H = sp.Function('H', positive=True)(t)
Hd = sp.Derivative(H, t)

ok = True


def check(label, expr, expect=0):
    global ok
    d = sp.simplify(sp.together(sp.expand(expr - expect)))
    good = d == 0
    ok = ok and good
    print(f"  [{'OK ' if good else 'FAIL'}] {label}")
    if not good:
        print(f"         residual: {d}")


# ------------------------------------------------------------- their notation
f = sp.Function('f', positive=True)         # arbitrary modified Friedmann fn
fpH = sp.Function('fp', positive=True)(H)   # f'(H), carried as its own symbol
Teff = sp.Symbol('T_eff', positive=True)

R_A = 1/H                                     # flat, their Eq. (4)
q = -1 - Hd/H**2                              # their Sec. II.1
T_A = (1 - q)/(4*sp.pi*R_A)                   # their Eq. (8)

Sdot_A = sp.pi*fpH/H**2*(1 + q)               # their Eq. (24)
Sdot_eff = 3*f(H)*(1 + w)*q/(2*H**2*Teff)     # their Eq. (23)

Hdot_std = -sp.Rational(3, 2)*H**2*(1 + w)    # barotropic total fluid, GR


def onshell(e):
    return sp.simplify(e.subs(Hd, Hdot_std).doit())


print("A. their Eq. (22), rederived from E = rho V_A (f = H^2)")
rho = 3*H**2/(8*sp.pi)
V_A = sp.Rational(4, 3)*sp.pi*R_A**3
check("Edot + p Vdot = 3 f (1+w) q / 2H^2",
      onshell(sp.diff(rho*V_A, t) + w*rho*sp.diff(V_A, t) - 3*H**2*(1 + w)*q/(2*H**2)))

print()
print("B. their horizon term (24) is S_h = A/4 when f = H^2")
check("pi f'(H)(1+q)/H^2  =  d/dt(pi rA^2)  at f'(H)=2H",
      onshell(Sdot_A.subs(fpH, 2*H) - sp.diff(sp.pi*R_A**2, t)))

print()
print("C. drop their Eq. (30): put the fluid at the HORIZON temperature")
tot_HK = Sdot_A.subs(fpH, 2*H) + Sdot_eff.subs(f(H), H**2).subs(Teff, T_A)
check("their (35) with T_eff=T_A, f=H^2  ==  Lemma 1, T_HK branch",
      onshell(tot_HK) - onshell(9*sp.pi*(1 + w)**2*H*R_A**2/(1 - 3*w)))

print()
print("D. the same with the Gibbons-Hawking temperature")
tot_GH = Sdot_A.subs(fpH, 2*H) + Sdot_eff.subs(f(H), H**2).subs(Teff, 1/(2*sp.pi*R_A))
check("their (35) with T_eff=T_GH, f=H^2  ==  Lemma 1, T_GH branch",
      onshell(tot_GH) - onshell(sp.Rational(9, 2)*sp.pi*(1 + w)**2*H*R_A**2))

print()
print("E. the specialised total is a perfect square in (1+w), phantom included")
for name, expr in (("HK", tot_HK), ("GH", tot_GH)):
    quot = sp.simplify(onshell(expr)/(1 + w)**2)
    check(f"{name}: Sdot_tot/(1+w)^2 has no zero at w=-1  [{sp.simplify(quot)}]",
          1 if sp.simplify(quot.subs(w, -1)) != 0 else 0, 1)
    val = sp.simplify(quot.subs(w, sp.Rational(-11, 10)).subs(H, 1))
    check(f"{name}: quotient > 0 at w=-1.1 (so phantom does not violate)",
          1 if val > 0 else 0, 1)

print()
print("F. their asymptotic argument (43)-(46), redone with T_eff = T_A")
A, kk, beta = sp.symbols('A k beta', positive=True)
qs = sp.Symbol('q', real=True)                  # q carries no power of A
F_A = beta*A**(kk - 2)                          # their Eq. (42)
fprime = -A**sp.Rational(3, 2)*sp.diff(F_A, A)/sp.sqrt(sp.pi)   # their Eq. (38)
H2 = 4*sp.pi/A
T_A_of_A = (1 - qs)/(2*sp.sqrt(sp.pi*A))        # T_A with H = sqrt(4 pi / A)

horizon = sp.pi*fprime/H2*(1 + qs)                          # their (24)
fluid_TA = 3*F_A*(1 + w)*qs/(2*H2*T_A_of_A)                 # (23) with T_eff = T_A
fluid_their = 3*F_A**(1/(1 + w))*(1 + w)*qs/(2*H2)          # their (33)


def exponent(e):
    """power of A in a single power-law term:  A d/dA log e"""
    return sp.simplify(sp.diff(sp.log(sp.powsimp(e, force=True)), A)*A)


e_hor, e_TA, e_their = exponent(horizon), exponent(fluid_TA), exponent(fluid_their)
print(f"   horizon term           ~ A^({e_hor})")
print(f"   fluid, T_eff = T_A     ~ A^({e_TA})")
print(f"   fluid, their Eq. (30)  ~ A^({e_their})")

check("at T_eff=T_A both terms carry the SAME power of A, for every k and w",
      sp.simplify(e_hor - e_TA))
check("under their (30) the mismatch IS the gap solved at their Eq. (45)",
      sp.simplify((e_hor - e_their) - ((kk - sp.Rational(3, 2)) - (kk - 2)/(1 + w))))

print()
print("G. the degeneracy is not special to k=1: perfect square for EVERY k")
# NB q must come from THEIR modified Friedmann Eq. (14), not from standard
# gravity.  The relation q=(1+3w)/2 holds only at k=1, and using it at general
# k silently mixes a modified background with a GR kinematic identity.
Hs, betas = sp.symbols('H beta', positive=True)
f_k = betas*(4*sp.pi)**(kk - 2)*Hs**(4 - 2*kk)          # f(H) implied by (42)
fp_k = sp.diff(f_k, Hs)
q_k = sp.simplify(-1 + 3*(1 + w)*f_k/(Hs*fp_k))          # from their Eq. (14)
check("q(k=1) is the standard-gravity value (1+3w)/2",
      sp.simplify(q_k.subs(kk, 1) - (1 + 3*w)/2))

T_A_k = (1 - q_k)*Hs/(4*sp.pi)
tot_k = sp.simplify(sp.pi*fp_k/Hs**2*(1 + q_k)
                    + 3*f_k*(1 + w)*q_k/(2*Hs**2*T_A_k))

quot_k = sp.simplify(tot_k/(1 + w)**2)
check("Sdot_tot/(1+w)^2 carries no further (1+w): finite and nonzero at w=-1",
      1 if sp.simplify(quot_k.subs(w, -1)) != 0 else 0, 1)
resid = sp.simplify(quot_k*(5 - 4*kk - 3*w))
check("the only remaining w-dependence is the factor (5-4k-3w)",
      1 if w not in resid.free_symbols else 0, 1)
check("at k=1, beta=4pi it is exactly Lemma 1's T_HK branch",
      sp.simplify(tot_k.subs(kk, 1).subs(betas, 4*sp.pi)
                  - 9*sp.pi*(1 + w)**2/(Hs*(1 - 3*w))))
# the positivity domain is precisely T_A > 0, not an extra assumption
check("5-4k-3w>0 is equivalent to T_A>0 (for k<2)",
      sp.simplify(sp.factor(sp.numer(sp.together(1 - q_k)))
                  - sp.factor(-(5 - 4*kk - 3*w))))
print("   -> Sdot_tot ~ (1+w)^2/(5-4k-3w) >= 0 wherever T_A > 0, for every k.")
print("      So the GSL constrains k not at all once the fluid sits at T_A,")
print("      and their Eq. (46) is carried entirely by their Eq. (30).")

print()
print("no contradiction: Lemma 1 is their Eq. (35) at T_eff = T_A,"
      if ok else "CHECKS FAILED")
if ok:
    print("and the degeneracy extends to every power-law exponent k.")
sys.exit(0 if ok else 1)
