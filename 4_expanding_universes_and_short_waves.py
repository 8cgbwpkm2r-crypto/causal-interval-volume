"""Expanding universes and short waves, without approximation (Theorems 4 and 5, Secs. VII and VIII of the paper).

Metric a(eta)^2 (-d eta^2 + dx^2) in d dimensions, clock at x = 0, tips at eta = -1 and 1: V/V0 = int a^d (1 - |x|)^(d-1) dx / ((2/d) (int a dx / 2)^d).
THEOREM. If the pressure is not negative, V >= V0, for every size. b = a^((d-3)/2) is concave exactly when p >= 0.
Proof tested here: with q = 2/(d-3), a = b^q, for every affine l >= 0: a^d >= l^(qd) + d l^(q(d-1)) (b^q - l^q) (convexity). Take the l with the largest
G(l) = int w [d l^(q(d-1)) b^q - (d-1) l^(qd)], w = (1-|x|)^(d-1). Stationarity: int rho g = int rho g x = 0, rho = l^(q(d-1)-1) w, g = b^q - l^q.
So int a^d w >= int l^(qd) w. b - l is concave, so g has the signs -, +, -, with zeros x1, x2; h = rho * (affine), h(x1) = h(x2) = 1, is log-concave, so
int g = int g (1 - h) <= 0: int a <= int l^q. For affine l the inequality is explicit.
A. p and b.  B. Random concave b, d = 4 to 8.  C. The steps of the proof.  D. Affine case.  E. Numbers: dust, radiation, our universe.
F. Outside matter and the area of the edge.  G. Fast waves of any polarization.  H. Curved sections.  I. Counting.  J. A short proof for p >= rho/3.
"""
import math

import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.optimize import minimize

rng = np.random.default_rng(3)
print("A. pressure and concavity")
e = sp.Symbol("eta")
for d in (4, 5, 6):
    X = [e, *sp.symbols("x1:%d" % d)]
    a = sp.Function("a", positive=True)(e)
    gm = sp.diag(-a**2, *[a**2] * (d - 1))
    gi = gm.inv()
    Ga = [[[sum(gi[i, m] * (sp.diff(gm[m, j], X[k]) + sp.diff(gm[m, k], X[j]) - sp.diff(gm[j, k], X[m])) for m in range(d)) / 2 for k in range(d)] for j in range(d)] for i in range(d)]
    ric = lambda j, k: sum(sp.diff(Ga[i][j][k], X[i]) - sp.diff(Ga[i][j][i], X[k]) + sum(Ga[i][i][m] * Ga[m][j][k] - Ga[i][k][m] * Ga[m][j][i] for m in range(d)) for i in range(d))
    R0, R1 = ric(0, 0), ric(1, 1)
    S = (-R0 + (d - 1) * R1) / a**2
    p, rho = (R1 - a**2 * S / 2) / a**2, (R0 + a**2 * S / 2) / a**2  # times 1/(8 pi G)
    b = a ** sp.Rational(d - 3, 2)
    assert sp.simplify(p + sp.Rational(2 * (d - 2), d - 3) * sp.diff(b, e, 2) / b / a**2) == 0 and sp.simplify(rho - sp.Rational((d - 1) * (d - 2), 2) * sp.diff(a, e) ** 2 / a**4) == 0
print("   8 pi G p = -(2 (d-2)/(d-3)) b''/(b a^2), b = a^((d-3)/2); 8 pi G rho = ((d-1)(d-2)/2) a'^2/a^4 >= 0")

N = 4000
gx, gw = np.polynomial.legendre.leggauss(6)
edges = np.linspace(-1, 1, N // 6 // 2 * 2 + 1)
x = (edges[:-1, None] + edges[1:, None]) / 2 + (edges[1:, None] - edges[:-1, None]) / 2 * gx
W = ((edges[1:, None] - edges[:-1, None]) / 2 * gw).ravel()
x = x.ravel()


def ratio(b, d):
    a = b ** (2 / (d - 3))
    return np.sum(W * a**d * (1 - abs(x)) ** (d - 1)) / (2 / d * (np.sum(W * a) / 2) ** d)


def concave():
    k = rng.integers(1, 6)
    s, c = rng.normal(size=k) * rng.choice([0.2, 1, 5]), rng.normal(size=k) * rng.choice([0.1, 1])
    b = np.min(c[:, None] + s[:, None] * x, axis=0) - rng.choice([0, 0, 1]) * rng.uniform(0, 3) * (x - rng.uniform(-1, 1)) ** 2
    lo = min(2 * b[0] - b[1], 2 * b[-1] - b[-2], b.min())
    return b - lo + rng.choice([0, 1e-6, 0.3, 3]) * np.ptp(b) + 1e-12


print("B. random concave b (minima of lines, parabolas, zeros at the ends)")
for d in range(4, 9):
    r = [ratio(concave(), d) for _ in range(4000)]
    print(f"   d = {d}: 4000 universes with p >= 0: V/V0 from {min(r):.6f} to {max(r):.2f}")
    assert min(r) > 1 - 1e-9
bad = [ratio(1 / (c_ - x), 4) for c_ in (1.1, 1.5, 4)]  # b convex: negative pressure
print("   convex b (negative pressure) can give less:", np.round(bad, 4), "; de Sitter:", round(ratio((1 / (1.5 - x)) ** 0.5, 4), 4))
assert ratio((1 / (1.5 - x)) ** 0.5, 4) < 1

print("C. the steps of the proof")
worst = 9
for trial in range(60):
    d = 4 + trial % 4
    q = 2 / (d - 3)
    b = concave()
    b = b / b.max()
    w = (1 - abs(x)) ** (d - 1)
    G = lambda z: -np.sum(W * w * (d * L_(z) ** (q * (d - 1)) * b**q - (d - 1) * L_(z) ** (q * d)))
    L_ = lambda z: np.exp(z[0]) * (1 + math.tanh(z[1]) * x)
    o = min((minimize(G, z0, method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-15, maxiter=4000)) for z0 in ([-0.3, 0.0], [-0.5, 1.0], [-0.5, -1.0])), key=lambda s_: s_.fun)
    l = L_(o.x)
    left, mid = np.sum(W * w * b ** (q * d)), np.sum(W * w * l ** (q * d))
    tb, tl = np.sum(W * b**q), np.sum(W * l**q)
    worst = min(worst, left - mid, tl - tb, mid - 2 / d * (tl / 2) ** d)
print(f"   60 universes: int a^d w >= int l^(qd) w, int a <= int l^q, affine inequality: smallest margin {worst:+.1e}")
assert worst > -1e-7

print("D. the affine case")
c = sp.Symbol("c", positive=True)
poly = sum(sp.binomial(8, 2 * k) * c ** (2 * k) * sp.Rational(12, (2 * k + 1) * (2 * k + 2) * (2 * k + 3) * (2 * k + 4)) for k in range(5)) - (1 + c**2 / 3) ** 4 / 2
print("   d = 4: difference =", sp.factor(sp.expand(poly)))
assert all(poly.subs(c, sp.Rational(k, 50)) > 0 for k in range(1, 51)) and sp.Poly(sp.expand(poly / c**2), c).all_coeffs()[-1] == sp.Rational(4, 15)
print("   d >= 5: int l^q <= 2 for q <= 1 and int l^(qd) w >= int w, by concavity and convexity")

print("E. numbers, from the beginning to the time t")
print(f"   dust {ratio(1 + x, 4):.6f}, radiation {ratio((1 + x) ** 0.5, 4):.6f}")
for w_ in (-0.3, -0.2, -1 / 6, -0.1, 0, 1 / 3, 1):
    print(f"   p = {w_:+.3f} rho: V/V0 = {ratio(np.maximum(1 + x, 1e-300) ** (1 / (1 + 3 * w_)), 4):.4f}")
Om, Or = 0.315, 9.2e-5  # Planck 2018
E_ = lambda s: math.sqrt(Or + Om * s + (1 - Om - Or) * s**4)  # d eta = da / E_
s_ = np.r_[0, np.geomspace(1e-7, 4, 6000)]
eta = np.r_[0, np.cumsum([quad(lambda s: 1 / E_(s), u, v)[0] for u, v in zip(s_[:-1], s_[1:])])]
for amax, name in ((1e-5, "radiation era"), (0.05, "matter era"), (0.5, ""), (1.0, "today"), (2.0, ""), (4.0, "")):
    et = np.interp(amax, s_, eta)
    a = np.interp((x + 1) / 2 * et, eta, s_)
    print(f"   our universe until a = {amax:g} {name}: V/V0 = {np.sum(W * a**4 * (1 - abs(x)) ** 3) / (0.5 * (np.sum(W * a) / 2) ** 4):.4f}")

def ours(amax):
    a = np.interp((x + 1) / 2 * np.interp(amax, s_, eta), eta, s_)
    return np.sum(W * a**4 * (1 - abs(x)) ** 3) / (0.5 * (np.sum(W * a) / 2) ** 4)


lo, hi = 1.0, 3.0
for _ in range(40):
    lo, hi = ((lo + hi) / 2, hi) if ours((lo + hi) / 2) > 1 else (lo, (lo + hi) / 2)
age = lambda am: quad(lambda s: s / E_(s), 0, am, limit=200)[0]
print(f"   it falls to 1 at a = {lo:.3f}, at {age(lo) / age(1):.3f} times the present age")
assert 1.05 < ours(1.0) < 1.15
print("F. a mass outside and the area of the edge at fixed proper time, units G M L^2 / b: volume element, light cones, clock:", 8, -16, 8, "sum", 8 - 16 + 8)

print("G. fast waves with rotating polarization, against light with R_uu = <gamma'^2>/2")
for n in (8, 16, 32):
    k, A = 2 * math.pi * n, 0.8 / n
    H = lambda u: -0.5 * A * k * k * u * (1 - u) * 4 * np.array([[math.cos(k * u), math.sin(k * u)], [math.sin(k * u), -math.cos(k * u)]]) \
        + 0.5 * A * 8 * (1 - 2 * u) * k * np.array([[-math.sin(k * u), math.cos(k * u)], [math.cos(k * u), math.sin(k * u)]]) - 0.5 * A * 8 * np.array([[math.cos(k * u), math.sin(k * u)], [math.sin(k * u), -math.cos(k * u)]])
    ww = lambda u: (4 * A * u * (1 - u) * k) ** 2 + (4 * A * (1 - 2 * u)) ** 2
    uu, wu = np.polynomial.legendre.leggauss(300)
    uu, wu = (uu + 1) / 2, wu / 2

    def vol(HH):
        def go(h_):
            r = solve_ivp(lambda z, y: np.r_[y[4:], (h_(z) @ y[:4].reshape(2, 2)).ravel()], (0, 1), np.r_[np.zeros(4), np.eye(2).ravel()], t_eval=None, dense_output=True, rtol=1e-9, atol=1e-12, method="DOP853")
            return r.sol
        f1, f2 = go(HH), go(lambda z: HH(1 - z))
        tot = 0
        for u, wq in zip(uu, wu):
            y1, y2 = f1(u), f2(1 - u)
            M = y1[4:].reshape(2, 2) @ np.linalg.inv(y1[:4].reshape(2, 2)) + y2[4:].reshape(2, 2) @ np.linalg.inv(y2[:4].reshape(2, 2))
            tot += 6 * wq / math.sqrt(np.linalg.det(M))
        return tot
    v1, v2 = vol(H), vol(lambda u: -0.25 * ww(u) * np.eye(2))
    print(f"   {n} turns: wave {v1:.5f}, light {v2:.5f}, difference of the increases {(v1 - v2) / (v2 - 1):+.4f}")
assert abs((v1 - v2) / (v2 - 1)) < 0.02

print("H. curved spatial sections (numbers, no proof)")
u4, w4 = np.polynomial.legendre.leggauss(200)


def curved(b_, R0, k):  # b on (-R0, R0), kappa = (3/(4 pi)) times the volume of a ball of radius R0 - |eta|
    e_, w_ = np.r_[(u4 - 1) / 2 * R0, (u4 + 1) / 2 * R0], np.r_[w4, w4] / 2 * R0
    R = R0 - abs(e_)
    kap = 0.75 * (2 * R - np.sin(2 * R)) if k > 0 else 0.75 * (np.sinh(2 * R) - 2 * R)
    return np.sum(w_ * kap * b_(e_) ** 8) / (np.sum(w_ * b_(e_) ** 2) ** 4 / 32)


low = min(curved(lambda z: np.sin((z + c_) / 2), R0, 1) for R0 in np.linspace(0.05, math.pi - 1e-3, 120) for c_ in np.linspace(R0, math.pi, 40))
print(f"   closed universes of dust, grid over both variables: least V/V0 = {low:.6f}")
assert low > 1
worst = 9
for _ in range(20000):
    R0 = rng.exponential(1.2) + 0.05
    al, be = np.exp(rng.normal(size=4) * 0.7), rng.uniform(0, 1, 4) * rng.choice([0, 1, 1], 4)
    worst = min(worst, curved(lambda z: np.min(al[:, None] * (np.exp(z / 2) - be[:, None] * np.exp(-z / 2 - R0)), axis=0), R0, -1))
print(f"   open expanding universes, density and pressure not negative, 20000 at random: least V/V0 = {worst:.9f}")
assert worst > 1 - 1e-9
G_, c_l, l0 = 6.674e-11, 2.998e8, 1.616e-35
print(f"I. counting: the mass at 1 m with 4 G M / b equal to the change 4 l0 / tau from an error l0 of a proper time of 1 s: {l0 / c_l * c_l**2 / G_:.1e} kg")
print("J. the short proof for p >= rho / 3 (a itself concave): 2 int kappa a >= (1/2) int a, and a^4 by convexity")
least = [9.0, 9.0]
for _ in range(4000):
    for m_ in (1, 2):
        a_ = concave() ** m_
        least[m_ - 1] = min(least[m_ - 1], (2 * np.sum(W * (1 - abs(x)) ** 3 * a_) - np.sum(W * a_) / 2) / np.sum(W * a_))
print(f"   a concave: least difference {least[0]:+.1e}; only sqrt(a) concave: {least[1]:+.3f}, so the last step fails and the full proof is needed")
assert least[0] > -1e-9 and least[1] < -0.01
