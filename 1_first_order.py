"""First-order change of the volume between two events (Lemma 1, Theorems 1 and 2, Eqs. 12 and 13 of the paper).

n = d - 2, a = r^(n-1) f = (L^(n+1) - r^(n+1))/(n (n+1)), g = int_r^L f. Interval |t| < L - r around a clock at r = 0.
A. Proof for a spherical perturbation h = A dt^2 + C dr^2 (the general case reduces to it: average over directions and choose the gauge):
   the first-order change of the volume at fixed proper time equals int f (G^tt + G^rr) - 2 int g [cones]. Total derivatives, checked symbolically.
B. With the gauge vector xi_t = g(r+) - g(r-), xi_r = g(r) - g(r+) - g(r-), r+- = (L + r +- t)/2, the cone terms disappear:
   dV = 8 pi G int_I { P (T^tt - T^rr) + Q T_perp } d^dx,  P = f(r) - f(r+) - f(r-),  Q = 2 xi_r / r,  T_perp = sum of the tangential pressures.
   Tested on random metrics in four dimensions against Eq. (3), the first-order volume from the volume element, the light cones and the clock.
C. f and g are convex for d >= 4 and vanish at L, and r+ + r- = L + r: so P, Q >= 0. In three dimensions P <= 0 (a mass is a conical deficit).
D. Uniform matter, Eq. (13), and a massless scalar field with a gradient in space (end of Sec. IV).
E. A mass at rest at the distance b, Eq. (12), from the Newtonian field alone (without Theorem 1): zero for b > L, positive for b < L.
"""
import math

import numpy as np
import sympy as sp

print("A. the proof, n = d - 2 left general")
t, r, L = sp.symbols("t r L", positive=True)
n = sp.Symbol("n", positive=True)
A, C = sp.Function("A")(t, r), sp.Function("C")(t, r)
f = (L ** (n + 1) - r ** (n + 1)) / (n * (n + 1) * r ** (n - 1))
Gtt = n / (2 * r**n) * sp.diff(r ** (n - 1) * C, r)
Grr = -n / (2 * r) * sp.diff(A, r) - n * (n - 1) / (2 * r**2) * C
Gtr = n / (2 * r) * sp.diff(C, t)
bulk = r**n * f * (Gtt + Grr) - (sp.Rational(1, 2) * r**n * (C - A) + sp.diff(n / 2 * f * r ** (n - 1) * (C - A), r))
assert sp.simplify(bulk) == 0
cone = r**n * (Gtt - Gtr) - n / 2 * (sp.diff(r ** (n - 1) * C, r) - sp.diff(r ** (n - 1) * C, t))
assert sp.simplify(cone) == 0
print("   r^n f (G^tt + G^rr) = r^n (C - A)/2 + d/dr[(n/2) f r^(n-1) (C - A)]; on t = L - r: r^n (G^tt + G^tr) = (n/2) d/dr[r^(n-1) C] along the cone")
# what is left on the axis and on the cones against the first-order volume
w = (L ** (n + 1) - r ** (n + 1)) / (n + 1)
assert sp.simplify(n / 2 * f * r ** (n - 1) - w / 2) == 0  # boundary term: + (w/2)(C - A) on each cone
assert sp.simplify(n * f * r ** (n - 1) - w) == 0  # cone term after one integration by parts: - w C on each cone; sum: - (w/2)(A + C)
V0 = 2 * L ** (n + 2) / ((n + 1) * (n + 2))
assert sp.simplify((n + 2) * V0 / (4 * L) - sp.limit(w / 2, r, 0, "+").subs(0 ** (n + 1), 0)) == 0 or sp.simplify((n + 2) * V0 / (4 * L) - L ** (n + 1) / (2 * (n + 1))) == 0
print("   cones: (w/2)(C - A) - w C = -(w/2)(A + C), w = (L^(n+1) - r^(n+1))/(n+1); axis: L^(n+1)/(2(n+1)) int A dt = (n+2) V0 mean(A)/2")
for k in range(1, 5):  # Eq. (6): the linear Einstein tensor of dt, dr perturbations, from the metric, d = 3 to 6
    e = sp.Symbol("e")
    ang = sp.symbols("x1:%d" % (k + 1))
    X = [t, r, *ang]
    d = k + 2
    diag = [-(1 - e * A), 1 + e * C]
    fac = r**2
    for j in range(k):
        diag.append(fac)
        fac = fac * sp.sin(ang[j]) ** 2
    gm, gi = sp.diag(*diag), sp.diag(*[1 / q for q in diag])
    Ga = [[[sum(gi[a, m] * (sp.diff(gm[m, b], X[c]) + sp.diff(gm[m, c], X[b]) - sp.diff(gm[b, c], X[m])) for m in range(d)) / 2 for c in range(d)] for b in range(d)] for a in range(d)]
    Ric = lambda b, c: sum(sp.diff(Ga[a][b][c], X[a]) - sp.diff(Ga[a][b][a], X[c]) + sum(Ga[a][a][m] * Ga[m][b][c] - Ga[a][c][m] * Ga[m][b][a] for m in range(d)) for a in range(d))
    R = {(b, c): Ric(b, c) for b, c in [(0, 1)] + [(j, j) for j in range(d)]}
    S = sum(gi[j, j] * R[j, j] for j in range(d))
    lin = lambda q: sp.simplify(sp.diff(q, e).subs(e, 0))
    assert sp.simplify(lin(R[0, 0] - gm[0, 0] * S / 2) - Gtt.subs(n, k)) == 0
    assert sp.simplify(lin(R[1, 1] - gm[1, 1] * S / 2) - Grr.subs(n, k)) == 0
    assert sp.simplify(lin(R[0, 1]) - Gtr.subs(n, k)) == 0
print("   linear Einstein tensor, Eq. (6), confirmed from the metric in three to six dimensions")
G_ = sp.Function("g")  # the vector of the proof of Theorem 1, for any g, with f = -g'
up, um = (L + r + t) / 2, (L + r - t) / 2
xt, xr = G_(up) - G_(um), G_(r) - G_(up) - G_(um)
fu = lambda q: -sp.Derivative(G_(q), q) if q.is_Symbol else -sp.Subs(sp.Derivative(G_(sp.Symbol("xi")), sp.Symbol("xi")), sp.Symbol("xi"), q)
assert sp.simplify((2 * sp.diff(xt, t) + fu(up) + fu(um)).doit()) == 0 and sp.simplify((sp.diff(xr, t) + sp.diff(xt, r)).doit()) == 0 and sp.simplify((2 * sp.diff(xr, r) + 2 * fu(r) - fu(up) - fu(um)).doit()) == 0
print("   the derivatives of the vector in the proof of Theorem 1: correct")

print("B. random metrics in four dimensions")
rng = np.random.default_rng(21)
gx, gw = np.polynomial.legendre.leggauss(30)
cu, wu = np.polynomial.legendre.leggauss(12)
ph = 2 * math.pi * np.arange(24) / 24
nn = np.array([[math.sqrt(1 - c * c) * math.cos(p), math.sqrt(1 - c * c) * math.sin(p), c] for c in cu for p in ph])
wn = np.repeat(wu, 24) * 2 * math.pi / 24
eta = np.diag([-1.0, 1, 1, 1])
F = lambda q: (1 / q - q * q) / 6
Gf = lambda q: (np.log(1 / q) - (1 - q**3) / 3) / 6
X = sp.symbols("t x y z", real=True)
et = sp.diag(-1, 1, 1, 1)


def einstein(h):
    d2 = lambda q, a, b: sp.diff(q, X[a], X[b])
    up = [et[i, i] for i in range(4)]
    tr = sum(up[i] * h[i, i] for i in range(4))
    R = sp.zeros(4)
    for a in range(4):
        for b in range(a, 4):
            R[a, b] = R[b, a] = sp.expand(sum(up[c] * (d2(h[c, b], c, a) + d2(h[c, a], c, b) - d2(h[a, b], c, c)) for c in range(4)) / 2 - d2(tr, a, b) / 2)
    S = sum(up[i] * R[i, i] for i in range(4))
    return (R - et * S / 2).applyfunc(sp.expand)


def direct(h):  # first-order volume at fixed proper time, L = 1
    tot = 0.0
    k1, k2 = np.c_[np.ones(len(nn)), nn], np.c_[np.ones(len(nn)), -nn]
    for y, wy in zip((gx + 1) / 2, gw / 2):
        for z, wz in zip(gx, gw):
            tot += 0.5 * wy * wz * (1 - y) * y * y * np.sum(wn * np.einsum("aij,ij->a", h(np.c_[np.full(len(nn), z * (1 - y)), y * nn]), eta))
        for s, k in ((y - 1, k1), (1 - y, k2)):
            tot -= 0.5 * wy * (1 - y**3) / 3 * np.sum(wn * np.einsum("ai,aij,aj->a", k, h(np.c_[np.full(len(nn), s), y * nn]), k))
    line = h(np.c_[gx, np.zeros((len(gx), 3))])[:, 0, 0]
    return tot + 4 * (2 * math.pi / 3) * 0.5 * np.sum(gw * line) / 2


for trial in range(3):
    h = sp.zeros(4)
    for a in range(4):
        for b in range(a, 4):
            h[a, b] = h[b, a] = sum(sp.Rational(int(rng.integers(-9, 10)), 10) * X[i] ** int(rng.integers(0, 3)) * X[j] ** int(rng.integers(0, 3)) for i in range(4) for j in range(4))
    H, Gs = sp.lambdify(X, list(h), "numpy"), einstein(h)
    T = sp.lambdify(X, [Gs[0, 0]] + [Gs[i, j] for i in (1, 2, 3) for j in (1, 2, 3)], "numpy")
    fill = lambda v, k, m: np.stack([np.broadcast_to(np.asarray(q, float), (k,)) for q in v], -1).reshape((k,) + m)
    want, got = direct(lambda P: fill(H(*P.T), len(P), (4, 4))), 0.0
    for y, wy in zip((gx + 1) / 2, gw / 2):
        q = y * y  # tames the logarithm at the centre
        for z, wz in zip(gx, gw):
            s = z * (1 - q)
            v = fill(T(np.full(len(nn), s), *(q * nn).T), len(nn), (10,))
            sp_ = v[:, 1:].reshape(-1, 3, 3)
            rr = np.einsum("ai,aij,aj->a", nn, sp_, nn)
            rp, rm = (1 + q + s) / 2, (1 + q - s) / 2
            P_, Q_ = F(q) - F(rp) - F(rm), 2 * (Gf(q) - Gf(rp) - Gf(rm)) / q
            got += wy * 2 * y * wz * (1 - q) * q * q * np.sum(wn * (P_ * (v[:, 0] - rr) + Q_ * (np.einsum("aii->a", sp_) - rr)))
    print(f"   metric {trial + 1}: direct {want:+.8f}, formula {got:+.8f}")
    assert abs(want - got) < 2e-5 * max(1, abs(want))

print("C. signs")
for d in range(3, 12):
    m = d - 2
    ff = lambda q: (q ** (1.0 - m) - q * q) / (m * (m + 1))
    gg = (lambda q: (1 - q - (1 - q**3) / 3) / 2) if m == 1 else (lambda q: (-np.log(q) - (1 - q**3) / 3) / 6) if m == 2 else (lambda q: ((q ** (2.0 - m) - 1) / (m - 2) - (1 - q**3) / 3) / (m * (m + 1)))
    q, s = np.meshgrid(np.linspace(0.001, 0.999, 400), np.linspace(-0.999, 0.999, 401))
    tt = s * (1 - q)
    rp, rm = (1 + q + tt) / 2, (1 + q - tt) / 2
    P_, Q_ = ff(q) - ff(rp) - ff(rm), gg(q) - gg(rp) - gg(rm)
    if d < 5 or d == 11:
        print(f"   d = {d}: P from {P_.min():+.1e} to {P_.max():+.1e}, Q r/2 from {Q_.min():+.1e} to {Q_.max():+.1e}")
    assert Q_.min() > -1e-12 and (P_.min() > -1e-12 if d > 3 else P_.max() < 1e-12)
q = sp.Symbol("q", positive=True)
print("   f'' n(n+1) =", sp.factor(sp.diff(q ** (1 - n) - q**2, q, 2)), "with q = r/L <= 1: >= (n-1) n - 2 >= 0 for n >= 2")

print("D. uniform matter in four dimensions, any size: relative change of the volume over tau^2 8 pi G")
yy, wy = (gx + 1) / 2, gw / 2
I = np.zeros(2)
for y, w1 in zip(yy, wy):
    q0 = y * y
    for z, w2 in zip(gx, gw):
        s = z * (1 - q0)
        rp, rm = (1 + q0 + s) / 2, (1 + q0 - s) / 2
        c = 4 * math.pi * w1 * 2 * y * w2 * (1 - q0) * q0 * q0 / (2 * math.pi / 3) / 4
        I += c * np.array([F(q0) - F(rp) - F(rm), 2 * (Gf(q0) - Gf(rp) - Gf(rm)) / q0])
grad = I[0] * 2 / 3 - I[1] / 3  # phi = z: averaged over directions T^tt - T^rr = 2/3 and T_perp = -1/3, times the square of the gradient
print(f"   scalar field with a gradient in space: {grad:.6f} (-1/180 = {-1 / 180:.6f}, that is -(2 pi/45) G phi_1^2 tau^2)")
assert abs(grad + 1 / 180) < 1e-6
print(f"   int P = {I[0]:.8f}, int Q = {I[1]:.8f}: dust {I[0]:.6f} (1/90 = {1 / 90:.6f}), light {I[0] * 2 / 3 + I[1] * 2 / 3:.6f} (1/30 = {1 / 30:.6f}), constant {I[0] * 2 - 2 * I[1]:.6f} (-1/18 = {-1 / 18:.6f})")
assert np.allclose([I[0], (I[0] + I[1]) * 2 / 3, 2 * I[0] - 2 * I[1]], [1 / 90, 1 / 30, -1 / 18], atol=1e-6)

# static matter: with T_perp = (r^2 p)'/r from the conservation law, Eq. (9) becomes 8 pi G int (P T^tt + f T^rr) (Sec. VIII C); p = T^rr = exp(-3 r^2) here
both = np.zeros(2)
for y, w1 in zip(yy, wy):
    q0 = y * y
    for z, w2 in zip(gx, gw):
        s = z * (1 - q0)
        rp, rm = (1 + q0 + s) / 2, (1 + q0 - s) / 2
        c = 4 * math.pi * w1 * 2 * y * w2 * (1 - q0) * q0 * q0
        p_ = math.exp(-3 * q0 * q0)
        both += c * p_ * np.array([-(F(q0) - F(rp) - F(rm)) + 2 * (Gf(q0) - Gf(rp) - Gf(rm)) / q0 * (2 - 6 * q0 * q0), F(q0)])
print(f"   static matter, term with the radial pressure: Eq. (9) {both[0]:.8f}, integrated by parts {both[1]:.8f}")
assert abs(both[0] - both[1]) < 1e-6
print("E. a mass at rest")
b, L, r = sp.symbols("b L r", positive=True)
out = 16 * sp.pi * (sp.integrate((L - r) * r**2 / b, (r, 0, L)) - sp.integrate(r**2 * r / b, (r, 0, L))) + 4 * (2 * sp.pi * L**4 / 3) / b
assert sp.simplify(out) == 0
inside = 16 * sp.pi * (sp.integrate((L - r) * r**2 / b, (r, 0, b)) + sp.integrate((L - r) * r, (r, b, L))
                       - sp.integrate(r**3 / b, (r, 0, b)) - sp.integrate(r**2 * (1 + sp.log(r / b)), (r, b, L))) + 8 * sp.pi * L**4 / (3 * b)
claim = 16 * sp.pi * (L**4 / (6 * b) - L**3 / 18 - L * b**2 / 6 + b**3 / 18 - L**3 / 3 * sp.log(L / b))
f = sp.lambdify((b, L), inside - claim)
assert abs(f(0.37, 1.0)) < 1e-12 and abs(f(0.8, 1.3)) < 1e-12
g = sp.lambdify(b, claim.subs(L, 1))
x = np.linspace(0.01, 0.9999, 2000)
assert np.all(g(x) > 0) and np.all(np.diff(g(x)) < 0)
print("   outside the interval: 0 exactly; inside, in units G M L^3: b/L = 0.1, 0.5, 0.9:", np.round(g(np.array([0.1, 0.5, 0.9])), 5))
