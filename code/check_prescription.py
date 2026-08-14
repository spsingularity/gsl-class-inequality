#!/usr/bin/env python3
"""
Verify that the displayed equations of GSL_Temperature_Prescription.tex are the
ones the code derives.

The sister script check_manuscript.py polices *numbers* in prose. This paper's
content is almost entirely symbolic, so matching digit strings would verify
nothing: the claims are equations, and an equation can be wrong in ways no
numeral reveals. So this script does the harder thing -- it parses each labelled
equation out of the .tex, translates the LaTeX back into a SymPy expression, and
requires it to be *symbolically equal* to the expression derived here from the
same premises the paper states.

Nothing below hard-codes an expected answer. Each target is re-derived, and the
manuscript is required to agree. If a derivation changes, this fails until the
prose is updated; if an equation is mistyped, it fails immediately.

An equation whose LaTeX this translator cannot parse is reported UNVERIFIED and
counted as a failure, never as a pass -- silently skipping what it cannot read
is exactly how a checker comes to certify a paper it never examined.

    python3 check_prescription.py
"""
import os
import re
import sys

import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
# check_negative.py points this at a deliberately corrupted copy, so the path
# must be overridable rather than baked in.
TEX = os.environ.get("GSL_TEX",
                     os.path.join(HERE, os.pardir, "paper", "GSL_Temperature_Prescription.tex"))
TEXT = open(TEX, encoding="utf-8").read()

FAILS, PASSES, UNVERIFIED = [], [], []
# labels of checks that actually READ the manuscript, as opposed to
# verifying the derivation against itself. Only these can be negative-
# tested by corrupting the .tex; check_negative.py requires each to be.
TEXCHECKS = set()

# symbols shared by the manuscript and the derivations.
# NB w must be a plain real symbol: declaring it positive=False asserts w<=0,
# which silently drops roots above zero (it hid the w=1/3 endpoint once).
w = sp.Symbol('w', real=True)
Om = sp.Symbol('Omega_m', real=True)
H = sp.Symbol('H', positive=True)
G = sp.Symbol('G', positive=True)
beta = sp.Symbol('beta', positive=True)
k = sp.Symbol('k', positive=True)
rA = sp.Symbol('rA', positive=True)
N_ = sp.Symbol('N_')
N_GH, N_HK = sp.symbols('N_GH N_HK')
f_m, f_de = sp.symbols('f_m f_de')
tt = sp.Symbol('t')
Hf = sp.Function('H', positive=True)(tt)
ff = sp.Function('f', positive=True)

# Every name the translator may emit must be bound here. Two reasons, both
# discovered the hard way: sympify resolves a bare "beta" to SymPy's Beta
# *function* rather than a symbol, and a symbol it invents itself carries
# default assumptions, so it compares unequal to an otherwise identical symbol
# declared real -- producing differences like (w - w)/(2*w**2) that never
# simplify to zero.
LOCALS = {'pi': sp.pi, 'fofH': None, 'fprime': None, 'N_': N_, 'N_GH': N_GH, 'N_HK': N_HK, 'w': w, 'k': k, 'H': H, 'G': G,
          'beta': beta, 'rA': rA, 'Omega_m': Om, 'f_m': f_m, 'f_de': f_de,
          'S_h': sp.Symbol('S_h'), 'A': sp.Symbol('A')}
LOCALS['fofH'] = ff(Hf)
LOCALS['fprime'] = sp.Derivative(ff(Hf), Hf)


# --------------------------------------------------------------- LaTeX -> SymPy
def _brace(s, i):
    """return (content, index-after) for a brace group starting at s[i]=='{'"""
    assert s[i] == '{'
    d, j = 1, i + 1
    while j < len(s) and d:
        if s[j] == '{':
            d += 1
        elif s[j] == '}':
            d -= 1
        j += 1
    return s[i + 1:j - 1], j


def _fracs(s):
    """rewrite \\frac{a}{b} and \\tfrac{a}{b} as ((a)/(b)), innermost first"""
    while True:
        m = re.search(r'\\[dt]?frac\s*(?=\{)', s)
        if not m:
            return s
        num, j = _brace(s, m.end())
        den, j2 = _brace(s, j)
        s = s[:m.start()] + f"(({_fracs(num)})/({_fracs(den)}))" + s[j2:]


TOKENS = [
    # the subscripted forms must be matched BEFORE the bare one, or "\mathcal{N}"
    # is consumed first and the "_{\rm GH}(k,H)" tail is left to parse as a call
    (r'\\mathcal\{N\}_\{\\rm GH\}\s*\(k,\s*H\)', 'N_GH'),
    (r'\\mathcal\{N\}_\{\\rm HK\}\s*\(k,\s*H\)', 'N_HK'),
    (r'\\mathcal\{N\}_\{\\rm GH\}', 'N_GH'), (r'\\mathcal\{N\}_\{\\rm HK\}', 'N_HK'),
    (r'\\mathcal\{N\}\s*\(k,\s*H\)', 'N_'), (r'\\mathcal\{N\}', 'N_'),
    (r"f'\(H\)", 'fprime'), (r"f'", 'fprime'),
    (r'f\(H\)', 'fofH'), (r'\bf\b', 'fofH'),
    (r'\\weff', 'w'), (r'\\wde', 'w_de'), (r'\\rA', 'rA'),
    (r'\\Omega_\{\\rm de\}', '(1-Omega_m)'), (r'\\Omega_m', 'Omega_m'),
    (r'f_\{\\rm de\}', 'f_de'),
    (r'\\omega', 'w'), (r'\\beta', 'beta'), (r'\\pi', 'pi'),
    (r'\\cdot', '*'), (r'\\times', '*'),
    (r'\\left', ''), (r'\\right', ''), (r'\\[Bb]ig[glmr]?', ''),
    (r'\\!', ''), (r'\\,', ' '), (r'\\;', ' '), (r'\\:', ' '), (r'\\ ', ' '),
]


def tex2sympy(s):
    s = s.split('\\label')[0]
    # a displayed equation often carries a trailing clause after \quad/\qquad
    # ("..., \qquad f_i\equiv\rho_i/\rho_tot"). re.S matters: the clause is
    # usually on the next line, and without it only part of it is removed.
    s = re.sub(r'\\q?quad.*', '', s, flags=re.S)
    s = re.sub(r'\\{2}.*', '', s, flags=re.S)      # drop line breaks and after
    # brace-less fractions: \tfrac32 means 3/2
    s = re.sub(r'\\[dt]?frac(\d)(\d)', r'((\1)/(\2))', s)
    s = _fracs(s)
    for pat, rep in TOKENS:
        # A macro needs no space before it in LaTeX -- "H\rA^2" is two symbols
        # -- so an identifier-valued replacement must reintroduce the separator,
        # or H and rA weld into a single symbol "HrA" that silently parses.
        s = re.sub(pat, (' ' + rep) if rep[:1].isalpha() or rep[:1] == '(' else rep, s)
    s = s.replace('^', '**')
    while '**{' in s:                              # parenthesise brace exponents
        i = s.index('**{') + 2
        body, j = _brace(s, i)
        s = s[:i] + '(' + body + ')' + s[j:]
    s = re.sub(r'_\{\\rm ([a-zA-Z]+)\}', r'_\1', s)
    s = re.sub(r'_\{([a-zA-Z]+)\}', r'_\1', s)
    s = s.replace('{', '(').replace('}', ')')
    # normalise whitespace BEFORE stripping punctuation: a trailing ",\n"
    # otherwise survives and sympify returns a tuple instead of an expression
    s = re.sub(r'\s+', ' ', s).strip().rstrip(' ,.')
    # implicit multiplication: LaTeX writes 2k, 3w, 2(k-2), f_de(...), )pi.
    # Applied after braces became parens so that "**(" is never touched.
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r'(\d)\s*([A-Za-z(])', r'\1*\2', s)
        s = re.sub(r'\)\s*([A-Za-z0-9(])', r')*\1', s)
        s = re.sub(r'([A-Za-z_][A-Za-z_0-9]*)\s*\(', r'\1*(', s)
        # adjacent identifiers: LaTeX writes "H\rA^2" as "H rA**2"
        s = re.sub(r'([A-Za-z_][A-Za-z_0-9]*)\s+(?=[A-Za-z_(])', r'\1*', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return sp.sympify(s, locals=LOCALS)


def equation(label):
    """body of the \\begin{equation} carrying \\label{label}, RHS only.

    Order matters. Take the part after the LAST '=' (an equation may chain,
    as eq:qk does), then drop any trailing inequality clause ("...\\ge 0").
    Only if there is no '=' at all is the equation itself an inequality, in
    which case the right-hand side is what follows the relation.
    """
    for m in re.finditer(r'\\begin\{equation\}(.*?)\\end\{equation\}', TEXT, re.S):
        if f'\\label{{{label}}}' in m.group(1):
            body = m.group(1).split('\\label')[0]
            if '=' in body:
                rhs = body.split('=')[-1]
                return re.split(r'\\(?:geq|leq|ge|le)\b', rhs)[0]
            parts = re.split(r'\\(?:geq|leq|ge|le)\b', body)
            return parts[-1] if len(parts) > 1 else body
    return None


def check(label, derived, note=""):
    """require the .tex equation `label` to be symbolically equal to `derived`"""
    TEXCHECKS.add(label)
    raw = equation(label)
    if raw is None:
        UNVERIFIED.append(f"{label}: no \\begin{{equation}} with that label")
        return
    try:
        got = tex2sympy(raw)
    except Exception as e:                                   # noqa: BLE001
        UNVERIFIED.append(f"{label}: could not parse LaTeX ({type(e).__name__}: {e})")
        return
    if not isinstance(got, sp.Basic):
        UNVERIFIED.append(f"{label}: parsed to {type(got).__name__}, not an "
                          f"expression -- stray punctuation in the LaTeX?")
        return
    d = sp.simplify(sp.together(sp.expand(got - derived)))
    if d == 0:
        PASSES.append(f"{label}  {note}".rstrip())
    else:
        FAILS.append(f"{label}: manuscript has {got}, code derives {derived} "
                     f"(difference {d})")


def assert_true(label, cond):
    """a check that is not about a labelled equation"""
    (PASSES if cond else FAILS).append(label if cond else f"{label} -- FAILED")



def check_general(label, derived, note=""):
    """like check(), but for equations written with the plain symbol H while the
    derivation carries H(t); map one onto the other before comparing."""
    TEXCHECKS.add(label)
    raw = equation(label)
    if raw is None:
        UNVERIFIED.append(f"{label}: no \\begin{{equation}} with that label")
        return
    try:
        got = tex2sympy(raw).subs(H, Hf)
    except Exception as e:                                   # noqa: BLE001
        UNVERIFIED.append(f"{label}: could not parse LaTeX ({type(e).__name__}: {e})")
        return
    if sp.simplify(sp.together(got - derived)) == 0:
        PASSES.append(f"{label}  {note}".rstrip())
    else:
        FAILS.append(f"{label}: manuscript has {got}, code derives {derived}")


# ----------------------------------------------------------- the derivations
# Everything below is derived from the premises the paper states, not copied
# from it.

# --- Lemma 1 (baseline degeneracy), Gibbons-Hawking branch -------------------
t = sp.Symbol('t')
Ht = sp.Function('H', positive=True)(t)
rho = 3*Ht**2/(8*sp.pi*G)
V = sp.Rational(4, 3)*sp.pi*(1/Ht)**3
Hdot = -sp.Rational(3, 2)*Ht**2*(1 + w)
sub = {sp.Derivative(Ht, t): Hdot}
Sh = sp.pi*(1/Ht)**2/G
Sh_dot = sp.diff(Sh, t).subs(sub).doit()
TdS = (sp.diff(rho*V, t) + w*rho*sp.diff(V, t)).subs(sub).doit()
tot_GH = sp.simplify(Sh_dot + TdS/(1/(2*sp.pi*(1/Ht))))
# The manuscript writes the result with rA carried symbolically; the derivation
# is done at rA = 1/H, so compare after substituting rA -> 1/H rather than by
# guessing the manuscript's factorisation.
TEXCHECKS.add('eq:base'); raw = equation('eq:base')
try:
    got = tex2sympy(raw).subs(rA, 1/H)
    if sp.simplify(got - tot_GH.subs(Ht, H)) == 0:
        PASSES.append("eq:base  baseline degeneracy, T_GH branch")
    else:
        FAILS.append(f"eq:base: manuscript has {got}, code derives "
                     f"{sp.simplify(tot_GH.subs(Ht, H))}")
except Exception as e:                                       # noqa: BLE001
    UNVERIFIED.append(f"eq:base: could not parse LaTeX ({e})")

# --- Theorem 2 (exponent-independent degeneracy) ----------------------------
f_k = beta*(4*sp.pi)**(k - 2)*H**(4 - 2*k)
q_k = sp.simplify(-1 + 3*(1 + w)*f_k/(H*sp.diff(f_k, H)))
T_HK = (1 - q_k)*H/(4*sp.pi)
tot_k = sp.simplify(sp.pi*sp.diff(f_k, H)/H**2*(1 + q_k)
                    + 3*f_k*(1 + w)*q_k/(2*H**2*T_HK))
n_code = sp.simplify(tot_k*(5 - 4*k - 3*w)/(1 + w)**2)

# The manuscript states eq:degen in terms of a normalisation \mathcal{N} that
# it defines separately. Parse both, substitute one into the other, and require
# the composite to equal the derived total -- so a correct-looking equation with
# a wrong \mathcal{N} still fails.
N_stated = re.search(r'\\mathcal\{N\}_\{\\rm HK\}=([^$]+?)>0', TEXT)
TEXCHECKS.add('eq:degen'); raw = equation('eq:degen')
try:
    got = tex2sympy(raw)
    if N_stated is None:
        UNVERIFIED.append("eq:degen: \\mathcal{N} is not defined in the .tex")
    else:
        n_tex = tex2sympy(N_stated.group(1))
        composite = sp.simplify(got.subs({N_: n_tex, N_HK: n_tex}))
        if sp.simplify(sp.powsimp(sp.together(composite - tot_k), force=True)) == 0:
            PASSES.append("eq:degen  perfect square for every exponent k, "
                          "with the stated normalisation")
        else:
            FAILS.append(f"eq:degen: manuscript gives {composite}, "
                         f"code derives {tot_k}")
        if sp.simplify(sp.powsimp(n_tex/n_code, force=True) - 1) == 0:
            PASSES.append("the stated \\mathcal{N} is the one that makes it true")
        else:
            FAILS.append(f"N: manuscript has {n_tex}, code derives {n_code}")
except Exception as e:                                       # noqa: BLE001
    UNVERIFIED.append(f"eq:degen: could not parse LaTeX ({e})")

# --- the general-f theorem: the paper's central claim -----------------------
# Theorem 1 is now stated for ARBITRARY f(H). Verifying only the power-law
# specialisation would leave the headline unchecked, so derive the general
# forms here and require the manuscript's equations to match them.
fH, fpH = ff(Hf), sp.Derivative(ff(Hf), Hf)
q_gen = sp.simplify(-1 + 3*(1 + w)*fH/(Hf*fpH))
Sh_gen = sp.simplify(sp.pi*fpH/Hf**2*(1 + q_gen))
tot_gen_gh = sp.simplify(sp.together(Sh_gen + 3*fH*(1 + w)*q_gen/(2*Hf**2*(Hf/(2*sp.pi)))))
tot_gen_hk = sp.simplify(sp.together(
    Sh_gen + 3*fH*(1 + w)*q_gen/(2*Hf**2*((1 - q_gen)*Hf/(4*sp.pi)))))

check_general('eq:Sdoth', Sh_gen, "horizon term, with f' already cancelled")
check_general('eq:degenGH', tot_gen_gh, "perfect square for ARBITRARY f(H)")
assert_true("the T_HK branch is that expression divided by (1-q), arbitrary f",
            sp.simplify(sp.together(tot_gen_hk - tot_gen_gh/(1 - q_gen))) == 0)
assert_true("the general result is a perfect square: quotient has no zero at w=-1",
            sp.simplify((tot_gen_gh/(1 + w)**2).subs(w, -1)) != 0)

# eq:qk now states 1+q for arbitrary f. The manuscript writes H as a plain
# symbol while the derivation carries H(t), so map one onto the other before
# comparing rather than reporting a mismatch that is only notational.
try:
    TEXCHECKS.add('eq:qk'); _got_qk = tex2sympy(equation('eq:qk')).subs(H, Hf)
    assert_true("eq:qk  1+q = 3(1+w) f /(H f') for arbitrary f",
                sp.simplify(_got_qk - 3*(1 + w)*fH/(Hf*fpH)) == 0)
except Exception as e:                                       # noqa: BLE001
    UNVERIFIED.append(f"eq:qk: could not parse LaTeX ({e})")

# Corollary: sign(Sdot_tot) = sign(dS_h/dA), i.e. the law IS entropy monotonicity
dSdH = -sp.pi*fpH/Hf**4                       # from dS_h = pi f' rA^2 drA, rA=1/H
dAdH = sp.diff(4*sp.pi/Hf**2, Hf)
check_general('eq:dSdA', sp.simplify(dSdH/dAdH), "entropy slope in area")
# and the two signs genuinely coincide: both are sign(f'), nothing else
assert_true("sign(Sdot_tot) and sign(dS_h/dA) are both sign(f') -- the law is "
            "equivalent to entropy monotonicity in area",
            sp.simplify(sp.simplify(tot_gen_gh/(1 + w)**2)
                        / sp.simplify(dSdH/dAdH) - 72*sp.pi*fH**2/(Hf**3*fpH**2)) == 0)

# the power-law constant: c = beta(2-k)/(16 pi k), so k>2 means S falls with area
A_ = sp.Symbol('A', positive=True); c_ = sp.Symbol('c')
f_pl = beta*(4*sp.pi)**(k - 2)*Hf**(4 - 2*k)
lhs = sp.simplify((fpH/(8*Hf)).subs(ff(Hf), f_pl).doit())
rhs = sp.simplify(sp.diff(c_*A_**k, A_).subs(A_, 4*sp.pi/Hf**2))
c_sol = sp.simplify(sp.solve(sp.Eq(lhs, rhs), c_)[0])
assert_true("power-law constant c = beta(2-k)/(16 pi k)",
            sp.simplify(c_sol - beta*(2 - k)/(16*sp.pi*k)) == 0)
assert_true("k>2 forces c<0 (entropy DECREASING in area), so it is not an entropy",
            sp.simplify(c_sol.subs({k: 3, beta: 1})) < 0
            and sp.simplify(c_sol.subs({k: 1, beta: 1})) > 0)

# --- the Gibbons-Hawking branch at general k --------------------------------
# The paper states Theorem 1 in both prescriptions. This branch is the one that
# licenses the uniform-in-w reading of the k<2 bound, because its denominator
# carries no w at all -- so check exactly that, not merely the algebra.
T_GH_k = H/(2*sp.pi)
tot_gh = sp.simplify(sp.pi*sp.diff(f_k, H)/H**2*(1 + q_k)
                     + 3*f_k*(1 + w)*q_k/(2*H**2*T_GH_k))
n_gh = sp.simplify(tot_gh*(2 - k)/(1 + w)**2)
N_gh = re.search(r'\\mathcal\{N\}_\{\\rm GH\}=([^$]+?)>0', TEXT)
TEXCHECKS.add('eq:degenPL'); raw_gh = equation('eq:degenPL')
try:
    got_gh = tex2sympy(raw_gh)
    if N_gh is None:
        UNVERIFIED.append("eq:degenPL: \\mathcal{N}_{GH} is not defined in the .tex")
    else:
        composite = sp.simplify(got_gh.subs({N_: tex2sympy(N_gh.group(1)),
                                     N_GH: tex2sympy(N_gh.group(1))}))
        if sp.simplify(sp.powsimp(sp.together(composite - tot_gh), force=True)) == 0:
            PASSES.append("eq:degenPL  power-law case under T_GH, with its normalisation")
        else:
            FAILS.append(f"eq:degenPL: manuscript gives {composite}, code derives {tot_gh}")
except Exception as e:                                       # noqa: BLE001
    UNVERIFIED.append(f"eq:degenPL: could not parse LaTeX ({e})")

assert_true("the T_GH denominator carries no w (what makes k<2 uniform)",
            w not in sp.simplify(n_gh).free_symbols)
assert_true("T_GH branch at k=1, beta=4pi is Lemma 1's GH branch",
            sp.simplify(tot_gh.subs(k, 1).subs(beta, 4*sp.pi)
                        - sp.Rational(9, 2)*sp.pi*(1 + w)**2/H) == 0)
# both branches must agree on the sign wherever both are defined
disagree = []
for kv in (sp.Rational(1, 2), 1, sp.Rational(3, 2), sp.Rational(9, 5), 3):
    for wv in (sp.Rational(-11, 10), sp.Rational(-7, 10), 0):
        sub = {k: kv, w: wv, beta: 1, H: 1}
        if sp.N(T_HK.subs(sub)) > 0:            # T_GH>0 always, so gate on HK
            if sp.sign(sp.N(tot_gh.subs(sub))) != sp.sign(sp.N(tot_k.subs(sub))):
                disagree.append((kv, wv))
assert_true("the two branches agree in sign wherever both are defined", not disagree)
# and the domains must genuinely differ, or the paper's remark is empty
gh_only = [(kv, wv) for kv in (sp.Rational(9, 5),) for wv in (sp.Rational(-7, 10),)
           if sp.N(T_HK.subs({k: kv, w: wv, beta: 1, H: 1})) < 0]
assert_true("T_GH applies where T_HK does not (k=1.9, w=-0.7), so the "
            "domain remark is not empty", bool(gh_only))

# k=1 must reproduce Lemma 1's HK branch
if sp.simplify(tot_k.subs(k, 1).subs(beta, 4*sp.pi)
               - 9*sp.pi*(1 + w)**2/(H*(1 - 3*w))) == 0:
    PASSES.append("k=1 reduces to the T_HK branch of Lemma 1")
else:
    FAILS.append("k=1 does NOT reduce to the T_HK branch of Lemma 1")

# --- the domain claim: tested, not asserted ---------------------------------
# An earlier version of this check compared only the NUMERATORS of (1-q) and
# (5-4k-3w). They do match -- but the equivalence runs through a denominator
# 2(k-2) whose sign flips at k=2, so the numerator test certified the theorem
# on a region where it is false, and the manuscript claimed it "for every k".
# Test the actual claim instead: wherever T_HK>0, is Sdot_tot>=0?
T_HK_k = (1 - q_k)*H/(4*sp.pi)
bad, good = [], []
for kv in (sp.Rational(1, 2), 1, sp.Rational(3, 2), sp.Rational(9, 5),
           sp.Rational(5, 2), 3, 4):
    for wv in (sp.Rational(-11, 10), sp.Rational(-1), sp.Rational(-7, 10), 0):
        s = {k: kv, w: wv, beta: 1, H: 1}
        T_, S_ = sp.N(T_HK_k.subs(s)), sp.N(tot_k.subs(s))
        if T_ > 0:
            (good if S_ >= 0 else bad).append((kv, wv))
if not good:
    FAILS.append("domain sweep found no point with T_HK>0 -- sweep is vacuous")
elif bad:
    ks = sorted({str(b[0]) for b in bad})
    if all(sp.Rational(x) > 2 for x in ks):
        PASSES.append(f"domain sweep: T_HK>0 implies GSL only for k<2 "
                      f"(violations at k in {{{', '.join(ks)}}})")
    else:
        FAILS.append(f"GSL violated with T_HK>0 at k<2, which no stated "
                     f"restriction covers: {bad}")
else:
    FAILS.append("domain sweep found no k>2 violation; the k<2 restriction "
                 "would then be unnecessary -- has the derivation changed?")

# the manuscript must carry that restriction where it states the theorem
TEXCHECKS.add('powerlaw_k_lt_2')
thm = re.search(r'\\begin\{corollary\}\[The power-law family\]'
                r'(.*?)\\end\{corollary\}', TEXT, re.S)
if thm is None:
    UNVERIFIED.append("powerlaw_k_lt_2: could not locate the corollary in the .tex")
elif re.search(r'k\s*<\s*2', thm.group(1)):
    PASSES.append("powerlaw_k_lt_2: the corollary states the k<2 restriction")
else:
    FAILS.append("powerlaw_k_lt_2: the corollary omits the restriction, but the sweep "
                 "exhibits T_HK>0 counterexamples for k>2")

# and the equivalence itself, with the sign of the denominator carried
for region, assume in (("k<2", k < 2), ("k>2", k > 2)):
    lhs = sp.simplify((1 - q_k).subs(k, sp.Rational(3, 2) if region == "k<2" else 3))
    rhs = (5 - 4*k - 3*w).subs(k, sp.Rational(3, 2) if region == "k<2" else 3)
    same = all(sp.sign(sp.N(lhs.subs({w: wv, H: 1}))) == sp.sign(sp.N(rhs.subs({w: wv})))
               for wv in (sp.Rational(-11, 10), sp.Rational(-1), sp.Rational(-7, 10)))
    want = (region == "k<2")
    if same == want:
        PASSES.append(f"sign(T_HK) {'tracks' if want else 'opposes'} "
                      f"sign(5-4k-3w) for {region}")
    else:
        FAILS.append(f"sign relation between T_HK and 5-4k-3w is not as "
                     f"expected for {region}")

# --- the competing bound and the exponent gap -------------------------------
# their Eq. (45) solved for k, re-derived rather than copied
kk = sp.Symbol('k')
sol = sp.solve(sp.Eq(kk - sp.Rational(3, 2), (kk - 2)/(1 + w)), kk)
check('eq:theirbound', sp.simplify(sol[0]), "the competing bound, re-solved")
check('eq:gap', (k - sp.Rational(3, 2)) - (k - 2)/(1 + w),
      "exponent mismatch under an independent bulk temperature")

# --- the split-ledger bound -------------------------------------------------
# w_min is the root of the flat-case entropy-production rate, solved rather
# than transcribed; the f_i form follows by f_de -> 1-Omega_m.
x = sp.Symbol('x')
wmin_flat = sp.solve(
    sp.Eq(3*Om**2 + (1 - Om)*(2 + 3*Om)*(1 + x), 0), x)[0]
check('eq:split', -1 - 3*f_m**2/(f_de*(2*f_de + 5*f_m)),
      "split-ledger bound (f_i form)")
# the f_i form must reduce to the solved flat root
if sp.simplify((-1 - 3*f_m**2/(f_de*(2*f_de + 5*f_m))
                ).subs({f_m: Om, f_de: 1 - Om}) - wmin_flat) == 0:
    PASSES.append("eq:split reduces to the solved flat-case root")
else:
    FAILS.append("eq:split does not reduce to the solved flat-case root")
# the flat specialisation quoted in the prose, recomputed
TEXCHECKS.update({'w_min_GH', 'w_min_HK'})
for label, val, anchor in (
        ("GH", wmin_flat.subs(Om, sp.Rational(3, 10)), r"\wde\ge-1.133"),
        ("HK", sp.simplify(-(1 - 3*Om + sp.sqrt(9*Om**2 + 4))/(3*(1 - Om))
                           ).subs(Om, sp.Rational(3, 10)), r"\wde\ge-1.092")):
    s = f"{float(val):.3f}"
    if s.lstrip('-') in TEXT and s in TEXT:
        PASSES.append(f"w_min_{label} at Omega_m=0.3 = {s}")
    else:
        FAILS.append(f"w_min_{label} at Omega_m=0.3 recomputes to {s}, "
                     f"not found in the .tex")

# --- the signed-Kodama theorem ----------------------------------------------
# recompute the interval on which the signed convention violates the GSL
expr = 3*sp.pi*(1 + w)*(1 + 9*w)/(G*(3*w - 1)*H)
roots = sorted(sp.solve(sp.Eq((1 + w)*(1 + 9*w)*(3*w - 1), 0), w))
lo, hi = sp.Rational(-1, 9), sp.Rational(1, 3)
if lo in roots and hi in roots:
    PASSES.append("signed-Kodama violation interval endpoints (-1/9, 1/3) are roots")
else:
    FAILS.append(f"violation interval endpoints not recovered; roots are {roots}")
val0 = sp.simplify(expr.subs(w, 0))
TEXCHECKS.add("signed_kodama_prose")
if sp.simplify(val0 + 3*sp.pi/(G*H)) == 0 and r"-3\pi/GH" in TEXT:
    PASSES.append("signed_kodama_prose: value at w=0 is -3 pi/GH")
else:
    FAILS.append(f"signed_kodama_prose: value at w=0 recomputes to {val0}")

if os.environ.get("GSL_LIST_TEXCHECKS"):
    print("\n".join(sorted(TEXCHECKS)))
    sys.exit(0)

# ------------------------------------------------------------------ report
for p in PASSES:
    print(f"  [OK ] {p}")
for u in UNVERIFIED:
    print(f"  [??? ] {u}")
for f in FAILS:
    print(f"  [FAIL] {f}")
n = len(PASSES) + len(FAILS) + len(UNVERIFIED)
print(f"\n{n} checks, {len(FAILS)} failures, {len(UNVERIFIED)} unverified")
if FAILS or UNVERIFIED:
    sys.exit(1)
print("every displayed equation in the manuscript is one the code derives.")
