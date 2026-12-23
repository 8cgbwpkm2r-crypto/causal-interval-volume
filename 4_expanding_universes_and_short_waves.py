"""Expanding universes and short waves, without approximation (Theorems 5 and 6 of the paper).

Metric a(eta)^2 [-d eta^2 + d X^2 + Sigma(X)^2 d Omega^2], Sigma = X, sin X, sinh X, clock at X = 0.
A. Density and pressure: the pressure is not negative exactly when psi'' <= -k psi/4, psi = sqrt(a) (flat space in d dimensions: psi = a^((d-3)/2) concave).
B. The inequalities of the proof of Theorem 6, for flat space in 4 to 10 dimensions, closed and open space.
C. r N >= x for single events in random universes with density and pressure >= 0, and the volume in flat universes of 4 to 8 dimensions.
D. Numbers: dust, radiation, pressure w rho, our universe.  E. A mass outside and the area of the edge.
F. Fast waves of any polarization against light (Theorem 5).  G. Counting.
"""
import math

import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_ivp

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

k = sp.Symbol("k")
psi = sp.Function("psi", positive=True)(e)
a = psi**2
rho, p = 3 * (sp.diff(a, e) ** 2 / a**2 + k) / a**2, -(2 * sp.diff(a, e, 2) / a**3 - sp.diff(a, e) ** 2 / a**4 + k / a**2)  # Friedmann equations, times 1/(8 pi G)
assert sp.simplify(rho - 3 / a**2 * (4 * sp.diff(psi, e) ** 2 / psi**2 + k)) == 0 and sp.simplify(p + (4 * sp.diff(psi, e, 2) / psi + k) / a**2) == 0
print("   d = 4 with curvature k: 8 pi G rho = (3/a^2)(4 psi'^2/psi^2 + k), 8 pi G p = -(1/a^2)(4 psi''/psi + k)")

print("B. the inequalities of the proof")
for n in range(2, 9):  # flat, d = n + 2, a = psi^q, q = 2/(n-1): (1 - b^2)^(-q) >= (mean of (1 + b s)^q)^n
    q = 2 / (n - 1)
    b = np.linspace(1e-3, 0.9999, 4001)
    assert np.all((1 - b * b) ** (-q) >= (((1 + b) ** (q + 1) - (1 - b) ** (q + 1)) / (2 * (q + 1) * b)) ** n * (1 - 1e-12))
X = np.linspace(1e-3, math.pi, 1200)[:, None]
s = np.linspace(0, 1, 1200)[None, :]
F = lambda t, C, S: ((1 + C) - t * abs(C - 1)) * ((X + S) + t * abs(S - X))
assert np.all(F(s / np.tan(X / 2) ** 2, np.cos(X), np.sin(X)) <= 4 * np.sin(X) + 1e-12)  # closed: the first bracket is positive
X = np.linspace(1e-3, 12, 1200)[:, None]
assert np.all(F(1 + s * (1 / np.tanh(X / 2) ** 2 - 1), np.cosh(X), np.sinh(X)) <= 4 * np.sinh(X) * (1 + 1e-12))  # open, density >= 0
print("   correct on a grid: flat (d = 4 to 10), closed, open")

print("C. random universes with density and pressure not negative")
eta = np.linspace(-1, 1, 1601)
for k, name in ((0, "flat"), (1, "closed"), (-1, "open")):
    low = 9
    for _ in range(3000):  # psi: the smallest of a few solutions of psi'' = -k psi/4
        R0 = rng.uniform(0.05, math.pi - 0.02) if k == 1 else 1.0 if k == 0 else rng.exponential(1.2) + 0.05
        z, m = eta * R0, rng.integers(1, 5)
        A = np.exp(rng.normal(size=m) * 0.7)[:, None]
        if k == 1:
            f_ = A * np.sin((z + rng.uniform(R0, 2 * math.pi - R0, m)[:, None]) / 2)
        elif k == 0:
            f_ = A * (1 + rng.uniform(-1, 1, m)[:, None] * z)
        else:
            f_ = A * (np.exp(z / 2) - (rng.uniform(0, 1, m) * rng.integers(0, 2, m))[:, None] * np.exp(-z / 2 - R0))
        a_ = np.maximum(f_.min(0), 0) ** 2
        tau = np.r_[0, np.cumsum((a_[1:] + a_[:-1]) / 2 * (z[1] - z[0]))]
        i = rng.integers(0, 1400, 40)
        j = np.minimum(i + 2 * rng.integers(40, 800, 40), 1600 - (i % 2))
        half = (z[j] - z[i]) / 2
        S = half if k == 0 else np.sin(half) if k == 1 else np.sinh(half)
        ok = (a_[i] > 1e-6) & (a_[j] > 1e-6)
        low = min(low, np.min((a_[(i + j) // 2] ** 2 * S / np.sqrt(a_[i] * a_[j]) / ((tau[j] - tau[i]) / 2))[ok], initial=9))
    print(f"   {name}: 3000 universes, 40 events each: least r N/x = {low:.6f}")
    assert low > 1 - 2e-5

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


for d in range(4, 9):
    r = [ratio(concave(), d) for _ in range(4000)]
    print(f"   d = {d}: 4000 universes with p >= 0: V/V0 from {min(r):.6f} to {max(r):.2f}")
    assert min(r) > 1 - 1e-9
bad = [ratio(1 / (c_ - x), 4) for c_ in (1.1, 1.5, 4)]  # b convex: negative pressure
print("   convex b (negative pressure) can give less:", np.round(bad, 4), "; de Sitter:", round(ratio((1 / (1.5 - x)) ** 0.5, 4), 4))
assert ratio((1 / (1.5 - x)) ** 0.5, 4) < 1

print("D. numbers, from the beginning to the time t")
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
assert abs(ours(1.0) - 1.112) < 2e-3 and abs(age(lo) / age(1) - 1.39) < 0.01
begin = lambda w_: ratio(np.maximum(1 + x, 1e-300) ** (1 / (1 + 3 * w_)), 4) - 1
lo, hi = -0.3, 0.0
for _ in range(40):
    lo, hi = (lo, (lo + hi) / 2) if begin((lo + hi) / 2) > 0 else ((lo + hi) / 2, hi)
print(f"   from the beginning V = V0 at p = {lo:.4f} rho, where a grows as the power {2 / (3 * (1 + lo)):.4f} of the time")
assert abs(lo + 0.186) < 1e-3
low, (gn, gv) = 9, np.polynomial.legendre.leggauss(80)
for d in (4, 5, 6, 7, 8, 11):  # closed and open space, universes of dust: r N^(2/(d-2)) / x; for d > 4 a test and not a theorem
    m_ = (d - 3) / 2
    for _ in range(3000):
        p_ = rng.uniform(0, math.pi / 2)
        X_ = min(rng.uniform(0, 1) * (math.pi / 2 - p_) / m_, 3.14)
        z_ = 1 + rng.exponential() * rng.choice([0.01, 1, 5])
        Y_ = rng.uniform(0, 1) * math.atanh(1 / z_) / m_
        for f_, S_, X1 in ((lambda e_: np.cos(m_ * e_ - p_) / math.cos(p_), math.sin(X_), X_), (lambda e_: np.cosh(m_ * e_) + z_ * np.sinh(m_ * e_), math.sinh(Y_), Y_)):
            low = min(low, S_ * (f_(X1) * f_(-X1)) ** (-1 / m_ / (d - 2)) / (np.sum(gv * f_(X1 * gn) ** (1 / m_)) * X1 / 2))
print(f"   closed and open universes of dust, d = 4 to 11: least value of r N^(2/(d-2)) / x = {low:.9f}")
assert low > 1 - 1e-9
# E. a mass M outside at the distance b, field h_tt = h_xx = h_yy = h_zz = 2 G M / distance: area of the edge at fixed proper time, units pi G M L^2 / b.
# Edge r = L + (shift), shift = -(alpha + beta)/2 with alpha = beta = int h_kk/2 dr = int 2/distance dr; the clock shows 2 L (1 - 1/b), so that L grows by the factor 1 + 1/b
c_, wc_ = np.polynomial.legendre.leggauss(60)
b_ = 1.7
dist = lambda r_, m: np.sqrt(r_ * r_ + b_ * b_ - 2 * r_ * b_ * m)
r_, wr_ = (c_ + 1) / 2, wc_ / 2
area = [2 * math.pi * np.sum(wc_ * 2 / dist(1.0, c_)), 2 * math.pi * np.sum(wc_ * -2 * np.array([np.sum(wr_ * 2 / dist(r_, m)) for m in c_])), 4 * math.pi * 2 / b_]
print("E. a mass outside, first-order change of the area of the edge in units pi G M L^2 / b, from the metric on the edge, the light cones and the clock: %.6f %.6f %.6f, sum %.0e" % (*(q * b_ / math.pi for q in area), sum(area)))
assert abs(sum(area)) < 1e-10

print("F. fast waves with rotating polarization, against light with R_uu = <gamma'^2>/2")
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
