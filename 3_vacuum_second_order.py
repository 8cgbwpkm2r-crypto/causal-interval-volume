"""The volume of a small causal interval in vacuum, in d dimensions (Eq. 14 of the paper is the case d = 4).

V/V0 = 1 + tau^4 d [(7 d^2 + 44 d + 58) E^2 + 3 (d + 6) H^2 - (3/2) D^2] / (2880 (d + 1)(d + 3)(d + 4)),
E_ij = C_0i0j, H_ijk = C_0ijk, D_ijkl = C_ijkl at the middle, for a clock along 0; E^2, H^2, D^2 the full contractions.
Eq. (79) of J. Wang, arXiv:1904.01034, has the same form with 7 d^3 + 58 d^2 + 146 d + 108 for E^2 and 6 (d + 2)(d + 6) for H^2; the numbers
here give 116 and 3, after which the factor d + 2 cancels. The same correction was published first by G. Pellegrin, doi:10.5281/zenodo.22051159.
A. Plane waves, exactly: E^2 = S, H^2 = 2 S, D^2 = 4 S, S the sum of the squares of the tidal field.
B. Kasner universes with two sets of equal exponents, clock at rest (H = 0), volumes by quadrature: E^2 and D^2 separately for d > 4.
C. A general curvature: a random Weyl tensor in normal coordinates at the middle, the squared distance to second order,
   2 sigma(p, x) = D^2 - C(D,p,D,p)/3 + (2/45)(u^2 + u.w) - w^2/45, u_a = C(D,p,a,p), w_a = C(D,p,a,D), D = x - p,
   checked against the Hamilton-Jacobi equation; then the volume between the two light cones by quadrature, all of E, H, D present.
"""
import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import sympy as sp
from scipy.optimize import brentq
from scipy.special import roots_gegenbauer

GX, GW = np.polynomial.legendre.leggauss(24)
X, WT = np.polynomial.legendre.leggauss(18)
TAU = np.array([0.5, 0.4, 0.3, 0.22])


def kasner(z):
    m, n, sign = z  # m exponents p, n exponents q: m p + n q = m p^2 + n q^2 = 1
    a, b, c = m + m * m / n, -2 * m / n, 1 / n - 1
    p = (-b + sign * math.sqrt(b * b - 4 * a * c)) / (2 * a)
    q = (1 - m * p) / n
    if min(abs(p - 1), abs(q - 1)) < 1e-9:
        return None  # flat
    d = m + n + 1

    def reach(k, s, lo, hi):
        t = (hi - lo) / 2 * GX + (lo + hi) / 2
        e = np.sqrt(s * s * t ** (-2 * p) + k * k * t ** (-2 * q))
        return (hi - lo) / 2 * np.sum(GW * s * t ** (-2 * p) / e), (hi - lo) / 2 * np.sum(GW * k * t ** (-2 * q) / e)

    def radius(th, lo, hi):
        f = lambda u: (lambda r: r[0] * math.cos(th) - r[1] * math.sin(th))(reach(math.cos(u), math.sin(u), lo, hi))
        u = brentq(f, 0, math.pi / 2, xtol=1e-15, rtol=1e-15)
        return math.hypot(*reach(math.cos(u), math.sin(u), lo, hi))

    def ratio(tau):
        lo, hi = 1 - tau / 2, 1 + tau / 2
        tot = flat = 0.0
        for th, wt in zip((X + 1) * math.pi / 4, WT * math.pi / 4):
            mid = brentq(lambda t: radius(th, lo, t) - radius(th, t, hi), lo + 0.3 * tau, hi - 0.3 * tau, xtol=1e-15)
            ang = math.sin(th) ** (m - 1) * math.cos(th) ** (n - 1) * wt
            flat += ang
            for x0, x1, first in ((lo, mid, True), (mid, hi, False)):
                t = (x1 - x0) / 2 * X + (x1 + x0) / 2
                r = np.array([radius(th, lo, y) if first else radius(th, y, hi) for y in t])
                tot += ang * (x1 - x0) / 2 * np.sum(WT * t * r ** (d - 1) / (d - 1))
        return tot / (flat * 2 * (tau / 2) ** d / (d * (d - 1)))

    coef = np.linalg.solve(np.vander(TAU**2, 4), [(ratio(t) - 1) / t**4 for t in TAU])[-1]
    ps = [p] * m + [q] * n
    E2 = sum((x * (x - 1)) ** 2 for x in ps)
    D2 = 4 * sum((ps[i] * ps[j]) ** 2 for i in range(d - 1) for j in range(i))
    return d, z, coef, E2, D2


def wave(d):  # exact second-order coefficient of S tau^4 for a constant plane wave
    k = sp.Rational(d - 2, 2)
    B = lambda a, b: sp.beta(a, b).rewrite(sp.gamma)
    return sp.simplify((B(k + 5, k + 2) / 45 + B(k + 3, k + 3) / 36) / B(k + 1, k + 1))


def weyl(d, rng):
    e = np.diag([-1.0] + [1.0] * (d - 1))
    A = rng.normal(size=(d,) * 4)
    A = A - A.transpose(1, 0, 2, 3)
    A = A - A.transpose(0, 1, 3, 2)
    A = A + A.transpose(2, 3, 0, 1)
    A = A - (A + A.transpose(0, 2, 3, 1) + A.transpose(0, 3, 1, 2)) / 3
    Ric = np.einsum("ac,abcd->bd", e, A)
    f = lambda a, b: np.einsum("ac,bd->abcd", a, b) - np.einsum("ad,bc->abcd", a, b)
    C = A - (f(e, Ric) + f(Ric, e)) / (d - 2) + np.sum(e * Ric) * f(e, e) / ((d - 1) * (d - 2))
    assert abs(np.einsum("ac,abcd->bd", e, C)).max() < 1e-12
    return e, C / math.sqrt((C**2).sum())


def sigma2(e, C, p, x, k):  # twice the world function between p and x for the curvature k C
    D = x - p
    A = np.einsum("bcad,c->bad", C, p)
    u, w = np.einsum("...b,bad,d->...a", D, A, p), np.einsum("...b,bad,...d->...a", D, A, D)
    dot = lambda a, b: np.sum(a * b * np.diag(e), axis=-1)
    return dot(D, D) - k * np.sum(D * u, axis=-1) / 3 + k * k * (2 / 45 * (dot(u, u) + dot(u, w)) - dot(w, w) / 45)


def metric(e, C, x, k):
    M = np.einsum("acbd,...c,...d->...ab", C, x, x)
    return e - k * M / 3 + k * k * 2 / 45 * M @ e @ M


def sphere(N, n=5):  # product rule on the unit sphere in N dimensions, exact to degree 9
    ph = math.pi * np.arange(2 * n) / n
    pts, w = np.c_[np.cos(ph), np.sin(ph)], np.full(2 * n, 0.5 / n)
    for m in range(3, N + 1):
        u, wu = roots_gegenbauer(n, (m - 2) / 2)
        pts = np.concatenate([np.c_[math.sqrt(1 - a * a) * pts, np.full(len(pts), a)] for a in u])
        w = np.concatenate([b / wu.sum() * w for b in wu])
    return pts, w


def between_cones(e, C, k, nn, w, d):
    P = np.zeros(d)
    P[0] = -1.0
    g, gw = np.polynomial.legendre.leggauss(8)
    at = lambda t, r: np.c_[t, r[:, None] * nn]
    h = 1e-5

    def cone(p, t, s):
        r = 1 - s * t
        for _ in range(5):
            r = r - sigma2(e, C, p, at(t, r), k) * 2 * h / (sigma2(e, C, p, at(t, r + h), k) - sigma2(e, C, p, at(t, r - h), k))
        return r

    edge = np.zeros(len(nn))
    f = lambda t: cone(P, t, -1) - cone(-P, t, 1)
    for _ in range(4):
        edge = edge - f(edge) * 2 * h / (f(edge + h) - f(edge - h))
    tot = 0.0
    for a, b, p, s in ((-1 + 0 * edge, edge, P, -1), (edge, 1 + 0 * edge, -P, 1)):
        for x0, w0 in zip(g, gw):
            t = (b - a) / 2 * x0 + (a + b) / 2
            r = cone(p, t, s)
            for y0, w1 in zip(g, gw):
                q = r * (y0 + 1) / 2
                tot += np.sum(w * (b - a) / 2 * w0 * w1 * r / 2 * q ** (d - 2) * np.sqrt(-np.linalg.det(metric(e, C, at(t, q), k))))
    return tot


pref = lambda d: sp.Rational(d, 2880 * (d + 1) * (d + 3) * (d + 4))
aE, aH, aD = (lambda d: 7 * d**2 + 44 * d + 58), (lambda d: 3 * (d + 6)), sp.Rational(-3, 2)

if __name__ == "__main__":
    print("A. plane waves")
    for d in range(4, 12):
        ours = pref(d) * (aE(d) + 2 * aH(d) + 4 * aD)
        publ = pref(d) / (d + 2) * (7 * d**3 + 58 * d**2 + 146 * d + 108 + 12 * (d + 2) * (d + 6) - 6 * (d + 2))
        assert wave(d) == ours
        if d < 7:
            print(f"   d = {d}: exact {wave(d)}, ours {ours}, published {publ}")
    print("   ours equals the exact value for d = 4 to 11")
    print("B. Kasner")
    jobs = [(m, d - 1 - m, s) for d in range(4, 10) for m in range(1, d - 1) if m <= d - 1 - m for s in (1, -1)]
    with ProcessPoolExecutor(max_workers=4) as ex:
        rows = [r for r in ex.map(kasner, jobs) if r]
    worst = 0
    for d in range(4, 10):
        sel = [r for r in rows if r[0] == d]
        err = max(abs(r[2] / float(pref(d) * (aE(d) * r[3] + aD * r[4])) - 1) for r in sel)
        old = max(abs(r[2] / float(pref(d) / (d + 2) * ((7 * d**3 + 58 * d**2 + 146 * d + 108) * r[3] - 1.5 * (d + 2) * r[4])) - 1) for r in sel)
        worst = max(worst, err)
        print(f"   d = {d}: {len(sel)} universes, largest relative error {err:.0e}; with the published coefficient {old:.0e}")
    assert worst < 1e-6
    print("   four dimensions: ", pref(4) * (aE(4) + 4 * aD), "E^2 +", pref(4) * aH(4) * 2, "B^2")
    print("C. a random Weyl tensor")
    rng = np.random.default_rng(12)
    for d in (4, 5):
        e, C = weyl(d, rng)
        p = np.zeros(d)
        p[0] = -1.0
        x = rng.normal(size=(6, d)) * 0.6
        res = []
        for k in (0.1, 0.05):
            gr = np.stack([(sigma2(e, C, p, x + 1e-5 * v, k) - sigma2(e, C, p, x - 1e-5 * v, k)) / 4e-5 for v in np.eye(d)], -1)
            res.append(abs(np.einsum("na,nab,nb->n", gr, np.linalg.inv(metric(e, C, x, k)), gr) - sigma2(e, C, p, x, k)).max())
        nn, w = sphere(d - 1)
        flat = 2 / (d * (d - 1))
        two = [(between_cones(e, C, k, nn, w, d) + between_cones(e, C, -k, nn, w, d) - 2 * flat) / (32 * k * k * flat) for k in (0.2, 0.1)]
        got = (4 * two[1] - two[0]) / 3
        E2, H2, D2 = (C[0, 1:, 0, 1:] ** 2).sum(), (C[0, 1:, 1:, 1:] ** 2).sum(), (C[1:, 1:, 1:, 1:] ** 2).sum()
        want = float(pref(d) * (aE(d) * E2 + aH(d) * H2 + aD * D2))
        print(f"   d = {d}: E^2, H^2, D^2 = {E2:.3f}, {H2:.3f}, {D2:.3f}; Hamilton-Jacobi residual falls by {res[0] / res[1]:.1f} (third order: 8); volume over formula {got / want:.8f}")
        assert abs(got / want - 1) < 1e-6 and 7 < res[0] / res[1] < 9
    print("   static time and a curved Ricci-flat space (E = H = 0, d > 4): less volume; in four dimensions D^2 = 4 E^2 and this term is never negative")
