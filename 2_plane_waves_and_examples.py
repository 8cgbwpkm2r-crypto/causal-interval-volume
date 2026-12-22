"""Plane waves of any profile (Theorem 3, Eqs. 16 to 20 of the paper), and the examples of Sec. V.

A. Exact volume in ds^2 = 2 du dv + x.H(u).x du^2 + dx^2: V/V0 = int det(M)^(-1/2) du / same with H = 0,  M = S'S^-1 + Sb'Sb^-1.
   y.M(u).y is the least value of int (x'^2 + x.H.x) over paths 0 -> y -> 0. Straight paths give tr M <= tr M0 + int w^2 tr H <= tr M0 when
   tr H <= 0 (null energy condition), so det M <= (tr M/n)^n <= det M0 and V >= V0, if there is no conjugate point.
   Also V is convex in H, so V[H] >= V[(tr H/n) 1]. Tested on random profiles in n = 1..4, and constant tr H against 3 (1 - x cot x)/x^2.
B. Fast vacuum wave against null dust of its mean energy, error split in 1/N^2 and higher order.
C. Three dimensions: the speed at which a particle starts to enlarge the volume.
D. String: first order against the exact wedge. Mass far inside: 4 G M / b = 4 times the redshift.
E. Energy that varies along the wave, Eq. (20); shear; flat space with one direction closed.
"""
import math

import numpy as np
from scipy.linalg import LinAlgError, cholesky_banded

rng = np.random.default_rng(5)


def volume(H, n, N=2000):
    """V/V0 for H(u) on [0, 1], N even; S, S' by RK4 from both ends. Returns (ratio, M on the grid), or None at or after a conjugate point:
    the action int (x'^2 + x.H.x) must be positive on paths that vanish at both ends, tested on the grid (error of order 1/N^2)."""
    assert N % 2 == 0
    u = np.linspace(0, 1, 2 * N + 1)
    Hs = np.array([H(q) for q in u])
    band = np.zeros((n + 1, n * (N - 1)))
    for i in range(n):
        for j in range(i + 1):
            band[i - j, j::n] = Hs[2:-1:2, i, j] + 2 * N * N * (i == j)
    band[n, :-n] = -N * N
    try:
        cholesky_banded(band, lower=True)
    except LinAlgError:
        return None

    def run(Hq):
        h = 1 / N
        S, D = np.zeros((n, n)), np.eye(n)
        out = [(S, D)]
        for k in range(N):
            a, b, c = Hq[2 * k], Hq[2 * k + 1], Hq[2 * k + 2]
            k1, l1 = D, a @ S
            k2, l2 = D + h / 2 * l1, b @ (S + h / 2 * k1)
            k3, l3 = D + h / 2 * l2, b @ (S + h / 2 * k2)
            k4, l4 = D + h * l3, c @ (S + h * k3)
            S, D = S + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4), D + h / 6 * (l1 + 2 * l2 + 2 * l3 + l4)
            out.append((S, D))
        return np.array([o[0] for o in out]), np.array([o[1] for o in out])

    S, D = run(Hs)
    Sb, Db = run(Hs[::-1])
    Sb, Db = Sb[::-1], Db[::-1]
    M = D[1:-1] @ np.linalg.inv(S[1:-1]) + Db[1:-1] @ np.linalg.inv(Sb[1:-1])
    M = (M + M.transpose(0, 2, 1)) / 2
    x = np.arange(1, N) / N
    assert np.linalg.eigvalsh(M).min() > 0
    y, y0 = np.r_[0, np.linalg.det(M) ** -0.5, 0], np.r_[0, (x * (1 - x)) ** (n / 2), 0]
    simpson = lambda q: (q[0] + q[-1] + 4 * q[1:-1:2].sum() + 2 * q[2:-1:2].sum()) / (3 * N)
    return simpson(y) / simpson(y0), M


def profile(n, size, trace):
    A = [rng.normal(size=(n, n)) * size for _ in range(4)]
    w, p = rng.uniform(1, 25, 4), rng.uniform(0, 6.3, 4)
    A = [(a + a.T) / 2 - np.trace(a) / n * np.eye(n) for a in A]
    return lambda q: sum(a * math.cos(wi * q + pi) for a, wi, pi in zip(A, w, p)) - trace * (1 + math.sin(7 * q)) / n * np.eye(n)


print("A. plane waves of any profile")
for x in (0.5, 1.5, 2.5):
    r = volume(lambda q: -x * x * np.eye(2), 2)[0]
    print(f"   null dust, x = {x}: {r:.8f}, closed form 3(1 - x cot x)/x^2 = {3 * (1 - x / math.tan(x)) / x**2:.8f}")
    assert abs(r - 3 * (1 - x / math.tan(x)) / x**2) < 1e-6
assert all(volume(lambda q: -k * k * np.eye(m), m, 600) is None for k in (math.pi, 4.0, 7.0) for m in (1, 2, 3))
assert volume(lambda q: -(3.1**2) * np.eye(2), 2, 600) is not None
print("   conjugate points are recognized, also when two or three directions focus together")
low, count = 9.0, 0
for n in (1, 2, 3, 4):
    for k in range(14):
        t = 0.0 if k % 2 == 0 else rng.uniform(0, 4)
        if n == 1 and t == 0:
            continue
        H = profile(n, rng.uniform(1, 9), t)
        a, b = volume(H, n, 600), volume(lambda q: np.trace(H(q)) / n * np.eye(n), n, 600)
        if a is None:
            continue
        assert a[0] >= b[0] - 1e-9 and b[0] >= 1 - 1e-9
        s = np.linspace(0, 1, 601)
        for i in (60, 300, 511):  # tr M <= n/(u (1 - u)) + int w^2 tr H, w = straight path of height 1 at u
            wt = np.minimum(s / s[i], (1 - s) / (1 - s[i])) ** 2 * np.array([np.trace(H(q)) for q in s])
            assert np.trace(a[1][i - 1]) <= n / (s[i] * (1 - s[i])) + (wt.sum() - (wt[0] + wt[-1]) / 2) / 600 + 1e-4
        low, count = min(low, a[0]), count + 1
print(f"   {count} random profiles with tr H <= 0: V/V0 never below its value for the averaged wave, smallest {low:.6f}")
gap = 9.0
for k in range(12):
    n = 2 + k % 2
    H1, H2 = profile(n, 5, 0), profile(n, 5, 2)
    a, b, m = volume(H1, n, 400), volume(H2, n, 400), volume(lambda q: (H1(q) + H2(q)) / 2, n, 400)
    if a and b:
        gap = min(gap, np.linalg.eigvalsh(m[1] - (a[1] + b[1]) / 2).min(), (a[0] + b[0]) / 2 - m[0])
print(f"   M concave and V convex in H: smallest margin {gap:+.1e}")
assert gap > -1e-6

print("B. fast vacuum wave h = a sin(2 pi N u) on 0 < u < 1; null dust of its mean energy gives R_uu / 30 at first order, x^2 = R_uu / 2")
for N, a in ((8, 0.008), (32, 0.002), (32, 0.0002), (64, 0.001)):
    w = 2 * math.pi * N
    H = lambda q: np.diag([1.0, -1.0]) * (-0.5 * a * w * w * math.sin(w * q))
    r = volume(H, 2, 200 * N)[0]
    Ruu = 0.5 * a * a * w * w / 2
    x = math.sqrt(Ruu / 2)
    print(f"   N = {N}, a = {a}: ratio to first order {(r - 1) / (Ruu / 30):.5f}, to the closed form of null dust {(r - 1) / (3 * (1 - x / math.tan(x)) / x**2 - 1):.5f}")
    if N == 32 and a == 0.002:
        assert abs((r - 1) / (Ruu / 30) - 1.0027) < 2e-4

print("C. three dimensions, L = 1, units 8 pi G E")
gx, gw = np.polynomial.legendre.leggauss(400)
f3, g3 = lambda r: (1 - r * r) / 2, lambda r: (1 - r - (1 - r**3) / 3) / 2


def particle3(b, v):
    te = (1 - b * b) / (1 + math.sqrt(1 - (1 - v * v) * (1 - b * b)))
    t = te * gx
    r = np.sqrt(b * b + v * v * t * t)
    vr2 = (v * v * t / r) ** 2
    P = f3(r) - f3((1 + r + t) / 2) - f3((1 + r - t) / 2)
    Q = 2 / r * (g3(r) - g3((1 + r + t) / 2) - g3((1 + r - t) / 2))
    return te * np.sum(gw * (P * (1 - vr2) + Q * (v * v - vr2)))


assert abs(particle3(0.3, 0.0) + 0.7**3 / 3) < 1e-9  # - (L - b)^3 / 3
print("   b = 0.3:", ", ".join(f"v = {v}: {particle3(0.3, v):+.4f}" for v in (0.0, 0.5, 0.6, 1.0)))
assert all(abs(((1 - r) ** 2 - t * t) / (4 * r) - (f3(r) - f3((1 + r + t) / 2) - f3((1 + r - t) / 2) + 2 / r * (g3(r) - g3((1 + r + t) / 2) - g3((1 + r - t) / 2)))) < 1e-12 for r, t in ((0.2, 0.5), (0.6, -0.3), (0.05, 0.9)))
print("   light: P + Q = ((L - r)^2 - t^2) L / (4 r) >= 0")
for b in (0.01, 0.3, 0.9):
    lo, hi = 0.0, 1.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if particle3(b, mid) < 0 else (lo, mid)
    print(f"   b = {b}: changes sign at v = {lo:.3f}")
    assert 0.3 < lo < 0.75

print("D. string and far mass in four dimensions, L = 1")
f4, g4 = lambda r: (1 / r - r * r) / 6, lambda r: (np.log(1 / r) - (1 - r**3) / 3) / 6


def string(b):  # T^tt = -T^zz = mu, units 8 pi G mu
    m, tot = math.sqrt(1 - b * b), 0.0
    for z, wz in zip(m * gx, m * gw):
        r = math.hypot(b, z)
        t = (1 - r) * gx
        P = f4(r) - f4((1 + r + t) / 2) - f4((1 + r - t) / 2)
        Q = 2 / r * (g4(r) - g4((1 + r + t) / 2) - g4((1 + r - t) / 2))
        tot += wz * (1 - r) * np.sum(gw * (P * (1 + z * z / r**2) - Q * (b * b / r**2)))
    return tot


for b in (0.3, 0.5):  # the wedge removed behind the string: angle 8 pi G mu, time extent 2 (L - r)
    m, wedge = math.sqrt(1 - b * b), 0.0
    for z, wz in zip(m * gx, m * gw):
        smax = math.sqrt(1 - z * z) - b
        s = smax * (gx + 1) / 2
        wedge -= wz * smax / 2 * np.sum(gw * s * 2 * (1 - np.sqrt((b + s) ** 2 + z * z)))
    print(f"   string at b = {b}: first order {string(b):+.7f}, exact wedge {wedge:+.7f}")
    assert abs(string(b) - wedge) < 1e-6
far = lambda b: 2 * (1 / (6 * b) - 1 / 18 - b * b / 6 + b**3 / 18 + math.log(b) / 3) * 8 * math.pi / (2 * math.pi / 3)
print("   mass deep inside: dV/V0 divided by 4GM/b:", [round(far(b) * b / 4, 4) for b in (0.1, 0.01, 0.001)])
assert abs(far(1e-4) * 1e-4 / 4 - 1) < 0.01

print("E. energy that varies along the wave, shear, a closed direction")
flat2 = np.eye(2)
R0 = 0.02
for name, prof, want in (("uniform", lambda q: 1.0, 1 / 30), ("30 s^2 (1 - s)^2", lambda q: 30 * q * q * (1 - q) ** 2, 1 / 21)):
    got = (volume(lambda q: -R0 / 2 * prof(q) * flat2, 2)[0] - 1) / R0
    print(f"   light without shear, mean R_uu the same, profile {name}: increase / R_uu U^2 = {got:.5f}, int u^2 (U - u)^2 R_uu du / U^3 gives {want:.5f}")
    assert abs(got / want - 1) < 3e-3
N, a = 60, 0.0016
w = 2 * math.pi * N
env = lambda q: q * (1 - q)  # a vacuum wave with a slow envelope acts as light with the profile above
wave2 = lambda q: 0.5 * a * math.sqrt(30) * (-2 * math.sin(w * q) + 2 * (1 - 2 * q) * w * math.cos(w * q) - env(q) * w * w * math.sin(w * q))
got = (volume(lambda q: wave2(q) * np.diag([1.0, -1.0]), 2, 200 * N)[0] - 1) / (a * a * w * w / 4)
print(f"   vacuum wave with that envelope: {got:.5f}, light with the same averaged profile {1 / 21:.5f}, with the same mean over the interval {1 / 30:.5f}")
assert abs(got * 21 - 1) < 0.01
shear = [volume(lambda q: np.diag([-1.0 + s_, -1.0 - s_]), 2)[0] for s_ in (0, 1, 2)]
print("   constant R_uu = 2 with shear 0, 1, 2: V/V0 =", np.round(shear, 5), ": R_uu alone does not fix the volume")
assert shear[0] < shear[1] < shear[2]
P = rng.uniform(-1, 1, (1000000, 4)) * [1, 0.4, 1, 1]
frac = (np.linalg.norm(P[:, 1:], axis=1) + abs(P[:, 0]) < 1).mean() * 6.4 / (2 * math.pi / 3)
print(f"   flat space with one direction closed, length 0.8 L: no conjugate points, V/V0 = {frac:.3f}")
assert frac < 0.72
