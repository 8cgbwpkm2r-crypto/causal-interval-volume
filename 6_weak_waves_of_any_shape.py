"""Weak gravitational waves of any shape (Theorem 3 and Appendix C). Units: half the interval = 1.

Metric e^(2 w Y) (-dt^2 + dr^2) + r^2 e^(2 K Y) gamma (dth - k)(dth - k): the light cones of the clock are t -+ r = const. K is kappa and w is zeta of the paper, ell is lambda_0, lam is lambda_2.
A. The electric solution for every l, Eq. (C3), in all six linear field equations.
B. The coefficients of the final forms, Eqs. (C2) and (C6).
C. The quadratic form that follows from the action, before any integration by parts, against Eq. (C6), for eight waves with l = 2 to 8.
D. Small intervals: the coefficients 17 and 3 of Eq. (14). An exact plane wave with profile h u against its multipoles: 1/315.
E. The signs of the coefficients on a grid.
"""
import math

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

t, r, L = sp.symbols("t r ell", positive=True)
d, lam = sp.diff, L - 2
box = lambda f: -d(f, t, 2) + d(f, r, 2)
div = lambda a, b: -d(a, t) + d(b, r)
dot = lambda a, b, x, y: -a * x + b * y


def fields(K):
    return -((L + 2) * K + 2 * r * d(K, r)) / lam, 2 * d(K, t) / lam, 2 * d(r**2 * K, r) / lam / r**2  # w, k_t, k_r


def first_order():
    K = sp.Function("K")(t, r)
    w, kt, kr = fields(K)
    F = d(kr, t) - d(kt, r)
    Du, Dv = lambda f: (d(f, t) - d(f, r)) / 2, lambda f: (d(f, t) + d(f, r)) / 2
    eqs = [
        Du(r**2 * (2 * Du(K) - L * (kt - kr) / 2)) + 2 * r * Du(w),
        Dv(r**2 * (2 * Dv(K) - L * (kt + kr) / 2)) - 2 * r * Dv(w),
        -2 * r**2 * (d(w, t) + d(K, t) - kt) - d(r**4 * F, r),
        4 * r * w - 2 * r**2 * (d(w, r) + d(K, r) - kr) - d(r**4 * F, t),
        8 * w + 4 * L * (K + w) + 4 * L * r * kr - 4 * box(r**2 * K) + 2 * L * div(r**2 * kt, r**2 * kr),
        4 * L * w - 4 * r**2 * box(w) - 4 * div(r**2 * d(K, t), r**2 * d(K, r)) + 2 * L * div(r**2 * kt, r**2 * kr),
    ]
    rr = d(K, t, 2) - 2 * d(K, r) / r + L * K / r**2  # K_rr from the wave equation
    for e in eqs:
        for n in (2, 1, 0):  # highest r-derivative first
            e = sp.expand(e.doit()).subs({d(K, r, 2 + n): d(rr, r, n), d(K, t, 1, r, 2 + n): d(rr, t, 1, r, n), d(K, t, 2, r, 2 + n): d(rr, t, 2, r, n)}).doit()
        for _ in range(2):
            e = sp.expand(e.subs(d(K, t, 1, r, 2), d(rr, t)).subs(d(K, r, 2), rr).doit())
        assert sp.simplify(e) == 0
    print("A. the electric-type solution satisfies the six linear equations for every l")


f = lambda x: (1 / x - x**2) / 6
g = lambda x: (-sp.log(x) - (1 - x**3) / 3) / 6
fp = lambda x: -(1 / x**2 + 2 * x) / 6
rp, rm = (1 + r + t) / 2, (1 + r - t) / 2
P = f(r) - f(rp) - f(rm)
Q = 2 / r * (g(r) - g(rp) - g(rm))
W = lambda F: d(F, r, 2) - d(F, t, 2)
C = lambda n: 2 * n * (n * (n - 2) - 4) * (P + Q) + n**2 / r + n * (8 * r**2 / 3 - 2 / (3 * r) - 4 * r * (fp(rp) + fp(rm))) + sp.Rational(4, 3) * (1 / r + 2 * r**2) + 4 * r * ((1 - 2 * r) / 3 + (1 / rp**2 + 1 / rm**2) / 6)
B = (1 / r + 2 * r**2) / 3 + 8 * P + 4 * Q + 4 * (f(rp) + f(rm))


def coefficients():
    raw = [
        (W(P), d(f(r), r, 2)),
        (W(r * Q), -2 * fp(r)),
        (B, r**4 * (-d(Q, t, 2) / r**2 + d(d(Q, r) / r**2, r))),
        (f(rp) + f(rm), -(r * d(Q, r) + 2 * P + Q)),
        (f(rp) - f(rm), r * d(Q, t)),
    ]
    assert all(sp.simplify(a - b) == 0 for a, b in raw)
    print("B. the relations between P, Q and f, and the coefficient for the magnetic parity: correct")


def steps():
    """for every l, from the Euler-Lagrange expressions: the terms with derivatives, Eq. (C4), for arbitrary weights; then the whole integrand of Eq. (C6) with the multiplier M, for the weights of Eq. (10)"""
    P0, Q0 = P, Q
    p, q, K, fa, fb, c = (sp.Function(n)(t, r) for n in ("p", "q", "K", "fa", "fb", "c"))

    def euler_lagrange(e):
        e = sp.expand(e.doit())
        jets = sorted((z for z in e.atoms(sp.Derivative) if z.expr == K), key=lambda z: -z.derivative_count)
        names = {z: sp.Dummy() for z in [*jets, K]}
        back = {v: z for z, v in names.items()}
        for z in [*jets, K]:
            e = e.xreplace({z: names[z]})
        E = d(e, names[K]).xreplace(back)
        for z in jets:
            E += (-1) ** z.derivative_count * d(d(e, names[z]).xreplace(back), *z.variables)
        return sp.expand(E.doit())

    w, kt, kr = (sp.expand(lam * e) for e in fields(K))
    k, F2 = lam * K, -2 * (d(kr, t) - d(kt, r)) ** 2
    S = -(8 * w**2 + 8 * L * k * w + 4 * L * w**2) - sp.Rational(1, 2) * L * r**4 * F2 + 4 * box(r**2 * k**2)
    Tp = (
        -4 * L * r**2 * div(w * kt, w * kr) - 8 * r**2 * k * box(w) - 4 * L * r**2 * dot(d(w, t), d(w, r), kt, kr) - 8 * r * d(k**2, r) - 4 * r**2 * box(k**2)
        + 4 * r**2 * dot(d(k, t), d(k, r), d(k, t), d(k, r)) - 4 * L * r**2 * dot(d(k, t), d(k, r), kt, kr) + 2 * L * r**2 * dot(kt, kr, kt, kr) - L * r**4 * F2
    )
    E = euler_lagrange(2 * r**2 * (w + k) ** 2 + (p * S + q * Tp) / 2)
    assert max(z.derivative_count for z in E.atoms(sp.Derivative) if z.expr == K) == 2
    a = 2 * L * r**2 * (4 * p + (L + 2) * q)
    want = {(t, 2): a + 8 * r**3 * d(q, r), (r, 2): 8 * r**4 - 24 * r**3 * d(q, r) - 16 * r**2 * (p + q) - a, (t, r): 16 * r**3 * d(q, t)}
    assert all(sp.expand(-E.coeff(d(K, *z)) / 2 - v) == 0 for z, v in want.items())
    M = 2 * r**2 * (8 * r * d(q, r) + 4 * (L + 1) * p + (L**2 + 2 * L + 4) * q)
    wave_eq = d(K, t, 2) - d(K, r, 2) - 2 * d(K, r) / r + L * K / r**2
    squares = c * K**2 + 8 * r**2 * (fa * (d(K, t) + d(K, r)) ** 2 + fb * (d(K, t) - d(K, r)) ** 2 + p * (d(K, t) ** 2 + d(K, r) ** 2)) + 8 * r**2 * (2 * K + r * d(K, r)) ** 2
    E = sp.expand(E + euler_lagrange(M * K * wave_eq) - euler_lagrange(squares))
    for z in [y for y in E.atoms(sp.Derivative) if y.expr == K] + [sp.Integer(1)]:
        co = E.coeff(z) if z != 1 else E.subs({y: 0 for y in E.atoms(sp.Derivative) if y.expr == K}).coeff(K)
        co = sp.expand(co.subs({p: P0, q: Q0, fa: f(rp), fb: f(rm), c: C(L)}).doit())
        assert co == 0 or all(sp.simplify(y) == 0 for y in sp.Poly(co, L).all_coeffs())
    print("   the terms with derivatives after integration by parts, Eq. (C4), and the whole integrand of Eq. (C6), for every l: correct")


G, wt = np.polynomial.legendre.leggauss(80)
ri = (G + 1) / 2
R = np.repeat(ri[:, None], 80, 1)
T = (1 - R) * G[None, :]
J = (wt / 2)[:, None] * (1 - R) * wt[None, :]
N = lambda e: sp.lambdify((r, t), e)(R, T) * np.ones_like(R)


def original(l, K):
    ell = l * (l + 1)
    w, kt, kr = (sp.expand(x.subs(L, ell)) for x in fields(K))
    F2 = -2 * (d(kr, t) - d(kt, r)) ** 2
    S = -(8 * w**2 + 8 * ell * K * w + 4 * ell * w**2) - sp.Rational(1, 2) * ell * r**4 * F2 + 4 * box(r**2 * K**2)
    Tp = (
        -4 * ell * r**2 * div(w * kt, w * kr) - 8 * r**2 * K * box(w) - 4 * ell * r**2 * dot(d(w, t), d(w, r), kt, kr) - 8 * r * d(K**2, r) - 4 * r**2 * box(K**2)
        + 4 * r**2 * dot(d(K, t), d(K, r), d(K, t), d(K, r)) - 4 * ell * r**2 * dot(d(K, t), d(K, r), kt, kr) + 2 * ell * r**2 * dot(kt, kr, kt, kr) - ell * r**4 * F2
    )
    return np.sum(J * (N(2 * r**2 * (w + K) ** 2) + (N(P) * N(sp.expand(S)) + N(Q) * N(sp.expand(Tp))) / 2))


def even(l, K):
    ell = l * (l + 1)
    k, a, b = N(K), N(d(K, t)), N(d(K, r))
    bulk = np.sum(J * (N(C(ell)) * k**2 + 8 * R**2 * (N(f(rp)) * (a + b) ** 2 + N(f(rm)) * (a - b) ** 2 + N(P) * (a**2 + b**2)) + 8 * R**2 * (2 * k + R * b) ** 2))
    kk = sp.lambdify((r, t), K)
    cones = np.sum(wt / 2 * ell * (8 + 4 * ri**3) / 3 * (kk(ri, 1 - ri) ** 2 + kk(ri, ri - 1) ** 2))
    return (bulk + cones) / (ell - 2) ** 2


def odd(l, phi):
    ell = l * (l + 1)
    return ell / 2 * np.sum(J * N(phi) ** 2 / R**4 * N(P + Q + B / (2 * (ell - 2))))


def wave(l, n):
    """K = r^l (t^n + ...), regular solution of the wave equation."""
    K, c = 0, sp.Integer(1)
    for j in range(n // 2 + 1):
        K += c * r ** (l + 2 * j) * t ** (n - 2 * j)
        c = c * (n - 2 * j) * (n - 2 * j - 1) / sp.Integer((l + 2 * j + 2) * (l + 2 * j + 3) - l * (l + 1))
    return K


def plane(h):
    """exact V/V0 for ds^2 = -du dv + h u (x^2 - y^2) du^2 + dx^2 + dy^2, u from -1 to 1."""
    def m(s):
        F = lambda y, z: [z[1], -s * h * y * z[0]]
        a, b = (solve_ivp(F, i, z, rtol=1e-12, atol=1e-14, dense_output=True).sol(G) for i, z in (((-1, 1), [0, 1]), ((1, -1), [0, -1])))
        return (a[1] * b[0] - a[0] * b[1]) / (a[0] * b[0])
    return 1.5 * np.sum(wt / np.sqrt(m(1) * m(-1)))


if __name__ == "__main__":
    first_order()
    coefficients()
    steps()
    q = [original(l, wave(l, n)) / even(l, wave(l, n)) - 1 for l, n in ((2, 0), (2, 1), (2, 3), (3, 0), (3, 2), (4, 1), (5, 2), (8, 1))]
    print("C. original form / positive form - 1, eight waves with l = 2 to 8: at most %.0e" % max(map(abs, q)))
    assert max(map(abs, q)) < 1e-8
    # the same step for functions that do not solve the wave equation: with the multiplier M of the paper
    for l, K in ((2, r**2 * (1 + t * r + 3 * r**3 - t**2)), (3, r**3 * (t**3 - 2 * r**2 + r * t)), (6, r**6 * (1 + 5 * r * t**2))):
        ell = l * (l + 1)
        wave_eq = N(d(K, t, 2) - d(K, r, 2) - 2 * d(K, r) / r + ell * K / r**2)
        M = 2 * R**2 * (8 * R * N(d(Q, r)) + 4 * (ell + 1) * N(P) + (ell**2 + 2 * ell + 4) * N(Q))
        start, end = original(l, K) * (ell - 2) ** 2, even(l, K) * (ell - 2) ** 2
        added = np.sum(J * M * N(K) * wave_eq)
        print("   l = %d, not a solution: before adding the multiple of the wave equation %+.1e, after %+.1e" % (l, start / end - 1, (start + added) / end - 1))
        assert abs((start + added) / end - 1) < 1e-10 and abs(start / end - 1) > 1e-4
    V0 = 2 * math.pi / 3
    # unit fields at the clock: K = r^2 gives E_ij = -3 d_i d_j(r^2 Y), phi = r^4 gives B_ij = (3/2) d_i d_j(r^2 Y); K = r^3: -2 d^3(r^3 Y), phi = r^5: d^3(r^3 Y)
    E2, B2, E3, B3 = 9 * 7.5 / math.pi, 9 / 4 * 7.5 / math.pi, 4 * 157.5 / math.pi, 157.5 / math.pi
    small = [even(2, r**2) / E2 / V0 / 16 * 10080, odd(2, r**4) / B2 / V0 / 16 * 10080]
    print("D. small intervals, tau^4/10080 times: %.8f E^2, %.8f B^2" % tuple(small))
    assert abs(small[0] - 17) < 1e-7 and abs(small[1] - 3) < 1e-7
    multipoles = (2 * (even(2, r**2 * t) / E2 + odd(2, r**4 * t) / B2) + (even(3, r**3) / E3 + odd(3, r**5) / B3) * 2 / 3) / V0
    assert abs(plane(0) - 1) < 1e-9
    p = [(plane(h) - 1) / h**2 for h in (0.2, 0.1)]
    exact = (4 * p[1] - p[0]) / 3
    print("   plane wave of profile h u: exact %.9f h^2, from its multipoles %.9f h^2, 1/315 = %.9f" % (exact, multipoles, 1 / 315))
    assert abs(exact - multipoles) < 2e-8
    x, y = np.meshgrid(np.r_[np.geomspace(1e-4, 0.05, 150), np.linspace(0.05, 0.9999, 400)], np.linspace(0, 0.9999, 400))
    ok = x + y < 0.9999
    c = [sp.lambdify((r, t), e)(x[ok], y[ok]) for e in (B, P + Q)]
    low = min((sp.lambdify((r, t), C(l * (l + 1)))(x[ok], y[ok]) * x[ok]).min() for l in range(2, 30))
    print("E. least value of r times the coefficient of K^2, l = 2 to 29: %.2f; least odd weight: %.3f" % (low, (c[1] + c[0] / 8).min()))
    assert low > 0 and (c[0] > 0).all() and (c[1] >= 0).all()
