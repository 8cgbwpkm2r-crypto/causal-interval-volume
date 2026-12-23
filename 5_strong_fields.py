"""Strong fields, event by event (Theorems 7 and 8 and the example of Sec. VIII). G = 1.

ds^2 = -N^2 du dv + r^2 dOmega^2, u and v the times of emission and return of light on the central clock, x = (v - u)/2.
A. Static bodies: d(rN)/dx >= 1, and random bodies integrated directly. A body with a singular surface that light reaches: less volume (why Theorem 7 needs a compact interval).
B. Dust: the algebra of Step 4 of the proof, a search for a shell with a negative contribution, and the whole formula K = (1/2) int K_s dn (K_s: contribution of a shell) on inhomogeneous clouds,
   the left side from the light rays, the right side from the motion of the shells.
C. Two flat balls joined along a thin shell: less volume. Smooth closed dust without crossing shells: r N < x for an event beyond the largest sphere.
D. Matter with pressure in strong fields (no proof): r N >= x in random strong fields if r grows outwards, p_t >= 0 and rho >= |p_r|; exceptions if the last two fail.
E. Weak fields: r N >= x at first order, Eq. (30).
Run time about 110 s with four processes.
"""
import math
import time
import warnings
from multiprocessing import Pool

import numpy as np
import sympy as sp
from scipy.integrate import cumulative_simpson, solve_ivp
from scipy.optimize import brentq

warnings.filterwarnings("ignore")
rng = np.random.default_rng(1)


def static_bodies():
    r, p = sp.symbols("r p", positive=True)
    N, m = sp.Function("N")(r), sp.Function("m")(r)
    slope = sp.diff(r * N, r).subs(sp.diff(N, r), N * (m + 4 * sp.pi * r**3 * p) / (r * (r - 2 * m))) * N * sp.sqrt(1 - 2 * m / r)
    assert sp.simplify(slope - N**2 * (1 - m / r + 4 * sp.pi * r**2 * p) / sp.sqrt(1 - 2 * m / r)) == 0
    R = np.linspace(1e-6, 1, 20001)
    D_, w_, s_, q_ = sp.symbols("D w s q")  # D = 4 pi r^2 (rho + p_r), w = m/r + 4 pi r^2 p_r, s = 1 - 2m/r, q = 8 pi r^2 p_t; r w' from the conservation law
    rw = D_ - w_ + q_ - D_ * w_ / s_
    assert sp.simplify(2 * w_ / s_ + (-2 * (D_ - w_) + rw) / (s_ + w_) + (D_ - w_) / s_ - (w_ / s_ + (w_ + q_) / (s_ + w_))) == 0  # static matter with p_t >= 0: d ln(d(rN)/dx)/d ln r >= 0 (Appendix D)
    low = 9
    for _ in range(300):  # any density and radial pressure >= 0, no horizon
        rho, pr = (sum(rng.exponential() * np.exp(-(((R - rng.uniform(0, 1)) / rng.uniform(0.05, 0.6)) ** 2)) for _ in range(3)) for _ in range(2))
        M = cumulative_simpson(4 * math.pi * R**2 * rho, x=R, initial=0)
        scale = rng.uniform(0.05, 0.95) / (2 * M / R).max()
        M, pr = M * scale, pr * rng.uniform(0, 0.1)
        ln = cumulative_simpson((M / R**2 + 4 * math.pi * R * pr) / (1 - 2 * M / R), x=R, initial=0)
        x = cumulative_simpson(np.exp(-ln) / np.sqrt(1 - 2 * M / R), x=R, initial=0)
        low = min(low, (R * np.exp(ln) - x)[1:].min() + 1)
    print("A. static bodies: formula for d(rN)/dx correct; 300 random bodies: least r N - x = %.1e (the integrals start at r = 1e-6)" % (low - 1))
    assert low > 1 - 1e-6
    r = 1 - np.linspace(1, 0, 400001)[:-1] ** 2  # 2 m = r^3, p_r = 0, singular at r = 1
    N = (1 - r * r) ** -0.25
    x = np.r_[0, np.cumsum(np.diff(r) / 2 * (1 / (N * np.sqrt(1 - r * r)))[[*range(1, len(r))]] + np.diff(r) / 2 * (1 / (N * np.sqrt(1 - r * r)))[:-1])]
    y = 4 * math.pi * r**2 * N / np.sqrt(1 - r * r) * np.maximum(5 - 2 * x, 0)
    v = np.sum((y[1:] + y[:-1]) / 2 * np.diff(r)) / (math.pi * 5**4 / 24)
    print("   body with a singular surface at r_1: r N >= x inside, light arrives after %.3f r_1, V/V0 = %.3f for tau = 5 r_1" % (x[-1], v))
    assert (r * N - x).min() > -1e-9 and abs(v - 0.775) < 2e-3


def J_(R, M, O):  # J(R, M) = int_R^O (1/r-1/O)^2/(1-2M/r)^2 dr
    a=O-2*M; d=np.maximum(R-2*M,1e-300); s=a/d; return a*(s-1/s-2*np.log(s))/O**2
def step_four():
    e, V, z, xi, p, h = sp.symbols("e V z xi p h", positive=True)
    mu = e**2 - V**2
    assert sp.simplify(e * V / mu**2 - V**2 / mu**2 - (1 - mu) / (2 * mu) - (1 - 1 / (e + V) ** 2) / 2) == 0  # Eq. (D3)
    chi = 1 / (1 - h) - 1
    assert sp.simplify((1 - h) ** 2 * (chi + chi**2 / 2 * (1 - 1 / p**2)) * 2 - (2 * h - h**2 * (1 + 1 / p**2))) == 0
    a = 1 - z
    neg = -(a**2) / p - (1 - z**2) * p
    n1 = neg.subs(p, sp.sqrt(a / (1 + z))) - neg.subs(p, e) - a / e * (sp.sqrt(a) - e * sp.sqrt(1 + z)) ** 2
    s = a * (1 - e**2) / (z * e**2)
    last = 2 * xi - 2 - z / s - 2 * z * sp.log(s)
    ee = sp.sqrt(1 - z**2) / xi
    n2 = ((z * e**2 * (s - 1 / s - 2 * sp.log(s)) - (sp.sqrt(a) - e * sp.sqrt(1 + z)) ** 2) / e**2 - last).subs(e, ee)
    n3 = s.subs(e, ee) - (xi**2 - 1 + z**2) / (z * (1 + z))
    pts = ((0.3, 0.2, 1.7), (0.8, 0.1, 2.5), (0.05, 0.6, 1.2))
    assert max(abs(sp.N(q.subs({z: i, e: j, xi: k}))) for q in (n1, n2, n3) for i, j, k in pts) < 1e-12
    g, w = np.polynomial.legendre.leggauss(60)
    low = 9
    for _ in range(60000):  # one branch: largest radius r_m, speed there, end anywhere outside 2M; r_O = 1
        M = 0.5 * rng.random() ** rng.choice([1, 3])
        rm = 2 * M + (1 - 2 * M) * rng.random() ** rng.choice([1, 2, 4])
        v0 = rng.exponential() * rng.integers(0, 2) * rng.choice([0.01, 0.3, 3])
        e0 = math.sqrt(1 - 2 * M / rm + v0 * v0)
        q = e0 + v0 + (e0 - v0) * (1 if rng.random() < 0.5 else rng.random()) * (g + 1) / 2
        r = 2 * M / (1 - 2 * e0 * q + q * q)
        rest = np.sum(w * ((1 - r * r) - (1 - r) ** 2 / q**2)) * (q[-1] - e0 - v0) / (g[-1] + 1) / (2 * M)
        first = e0 * J_(rm, M, 1.0)
        low = min(low, (first + rest) / (first + abs(rest) + 1e-300))
    print("B. dust: algebra of Step 4 correct; 60000 branches: least contribution divided by its size %.3f" % low)
    assert low > 0


def case(n=500,nt=1400):
    amp=10**rng.uniform(-1.6,.25); c=rng.uniform(.2,1.2); k=rng.integers(0,3); rmax=1.
    r=np.linspace(0,rmax,n); rho=amp*[1+0*r,np.exp(-(r/c)**2),np.exp(-((r-.5*c)/.3)**2)+.05][k]; q=4*math.pi*rho*r*r; M=np.r_[0,np.cumsum((q[1:]+q[:-1])/2*r[1])]
    h0,h1=rng.uniform(-.7,.7,2); U=(h0+h1*r)*r; tE=U*U-2*np.divide(M,r,out=0*M,where=r>0)
    if (1+tE).min()<.02: return None
    W=np.sqrt(1+tE); T=1.3; dt=T/nt
    def ev(sg):
        R=r.copy();V=U.copy();o=[R];v=[V]; acc=lambda R:-np.divide(M,R*R,out=0*M,where=R>0); d=sg*dt
        for _ in range(nt):
            a1=V;b1=acc(R);a2=V+d/2*b1;b2=acc(R+d/2*a1);a3=V+d/2*b2;b3=acc(R+d/2*a2);a4=V+d*b3;b4=acc(R+d*a3); R=R+d/6*(a1+2*a2+2*a3+a4);V=V+d/6*(b1+2*b2+2*b3+b4); o.append(R);v.append(V)
        return np.array(o),np.array(v)
    with np.errstate(all='ignore'): A,Av=ev(1);B,Bv=ev(-1)
    R=np.r_[B[::-1],A[1:]];V=np.r_[Bv[::-1],Av[1:]];t=np.linspace(-T,T,2*nt+1)
    j=int(rng.integers(n//3,n)); tO=rng.uniform(-.2,.2); dr=r[1]
    Rp=np.gradient(R,dr,axis=1,edge_order=2);Vp=np.gradient(V,dr,axis=1,edge_order=2)
    def at(Z,tt,i): x=(tt+T)/dt; k=int(x); f=x-k; return Z[k,i]*(1-f)+Z[k+1,i]*f
    edge={};lz=0
    for sg in (1,-1):   # sg=+1 out-edge backwards in time to the centre, -1 in-edge forward in time
        tt=tO; path=[tO]
        for i in range(j,0,-1):
            if abs(tt)>T-3*dt: return None
            f1=at(Rp,tt,i)/W[i]; g1=at(Vp,tt,i)/W[i]; tp=tt-sg*dr*f1
            if abs(tp)>T-3*dt: return None
            f2=at(Rp,tp,i-1)/W[i-1]; g2=at(Vp,tp,i-1)/W[i-1]; tt=tt-sg*dr*(f1+f2)/2; lz+=sg*dr*(g1+g2)/2; path.append(tt)
            if not (f1>0 and f2>0): return None
        edge[sg]=np.array(path[::-1])
    t1,t2=edge[1],edge[-1]; x=(t2[0]-t1[0])/2; O=at(R,tO,j); om=lz/2
    R1=np.array([at(R,t1[i],i) for i in range(j+1)]);R2=np.array([at(R,t2[i],i) for i in range(j+1)]);U1=np.array([at(V,t1[i],i) for i in range(j+1)]);U2=np.array([at(V,t2[i],i) for i in range(j+1)])
    if (np.diff(R1)<=0).any() or (np.diff(R2)<=0).any() or (W[:j+1]+U1<=0).any() or (W[:j+1]-U2<=0).any(): return None
    P=np.zeros(j+1)
    for i in range(1,j+1):
        g,w=np.polynomial.legendre.leggauss(12); ts=t1[i]+(g+1)/2*(t2[i]-t1[i]); Ri=np.array([at(R,s,i) for s in ts]); Ui=np.array([at(V,s,i) for s in ts]); mu=1-2*M[i]/Ri; ww=1/Ri-1/O
        if mu.min()<=0 or Ri.max()>O*(1+1e-9): return None
        P[i]=W[i]*(J_(R1[i],M[i],O)+J_(R2[i],M[i],O))+np.sum(w)*0+(t2[i]-t1[i])/2*np.sum(w*(ww/O-ww**2*M[i]/(Ri*mu)-ww**2*Ui**2/mu**2))
    dm=np.gradient(M,dr)/W; f=dm[:j+1]*P; f[0]=0; K2=.5*np.sum((f[1:]+f[:-1])/2)*dr
    return om+1-x/O, K2, P[1:].min(), math.log(O*math.exp(om)/x), (2*M[j]/O)


def dust(seed):
    global rng
    rng = np.random.default_rng(seed)
    t0, found = time.time(), []
    while time.time() - t0 < 20:
        o = case()
        if o:
            found.append(o)
    return np.array(found)


def balls(T, n=700):
    """volume over V0; lengths in units of r_max, t the flat time, sinh(chi) = -tan t the motion of the shell; r2 < 0 lies beyond the opposite centre and is counted already"""
    g, w = np.polynomial.legendre.leggauss(n)
    U = g * T / 2

    def root(F):
        a, b = np.full(n, -1.5707), np.full(n, 1.5707)
        for _ in range(50):
            c = (a + b) / 2
            a, b = np.where(F(c) < 0, c, a), np.where(F(c) < 0, b, c)
        return a

    t1, t2 = root(lambda t: t - np.cos(t) - U)[:, None], root(lambda t: t + np.cos(t) - U)[None, :]
    x = (U[None, :] - U[:, None]) / 2
    r2 = (t1 + np.cos(t1) - t2 + np.cos(t2)) / 2
    y2 = np.where(t1 >= t2, x * x, np.maximum(r2, 0) ** 2 * np.exp(2 * np.arctanh(np.sin(t2)) - 2 * np.arctanh(np.sin(t1))))
    k = np.outer(w, w) * (x > 0)
    return np.sum(k * y2) / np.sum(k * x * x)


def order(T, n=4001):
    """two balls: radial geodesics from p that cross the shell at the times s keep their order in the second ball until they leave the interval, and do not meet the shell again.
    Returns the least distance of neighbours times n (it is linear in t, so that both ends are enough) and the least distance from the shell"""
    al = brentq(lambda a: a + math.cos(a) - T / 2, 0, 0.7391)
    s = np.linspace(-al, al, n)
    v, shell = np.cos(s) / (s + T / 2), -np.sin(s)
    u = (v - shell) / (1 - v * shell)  # speed relative to the shell
    w = (u - shell) / (1 - u * shell)  # speed towards the opposite centre
    end = (np.cos(s) + w * s - math.cos(al) + al) / (1 + w)
    r = lambda k, t: np.cos(s[k]) - w[k] * (t - s[k])
    a, b = np.arange(n - 1), np.arange(1, n)
    first, last = s[1:], np.minimum(end[1:], end[:-1])
    t = s + np.linspace(0, 1, 40)[1:, None] * (end - s)
    return min((r(b, first) - r(a, first)).min(), (r(b, last) - r(a, last))[last >= first].min()) * n, (np.cos(t) - np.cos(s) + w * (t - s)).min()


def beyond_largest_sphere(chi):
    """dust at rest at t = 0, r = sin(chi) then, 2m(r) = 0.001 r^3 + 0.999 ((r - 0.85)/0.15)^2 (second term for r > 0.85), largest sphere r = 1 at chi = pi/2; event at t = 0.
    Returns r N/x from the two radial light rays, and the least distance between neighbouring shells in the triangle (relative to t = 0): positive means that shells do not cross"""
    M2 = lambda r: 0.001 * r**3 + (0.999 * ((r - 0.85) / 0.15) ** 2 if r > 0.85 else 0)
    A = lambda c: math.sqrt(math.sin(c) ** 3 / M2(math.sin(c)))
    W = lambda c: math.copysign(math.sqrt(max(1 - M2(math.sin(c)) / math.sin(c), 0)), math.cos(c))

    def width(c, t):  # (dr/dchi)/W, the proper distance per dchi
        if abs(c - math.pi / 2) < 1e-4:
            return (width(math.pi / 2 - 1.01e-4, t) + width(math.pi / 2 + 1.01e-4, t)) / 2
        a = A(c)
        e = brentq(lambda y: (y + math.sin(y)) / 2 - abs(t) / a, 0, math.pi)
        return (math.cos(c) * math.cos(e / 2) ** 2 + math.sin(c) * math.tan(e / 2) * abs(t) / a**2 * (A(c + 1e-5) - A(c - 1e-5)) / 2e-5) / W(c)

    ray = solve_ivp(lambda c, y: [-width(c, y[0]), -(width(c, y[0] + 1e-5) - width(c, y[0] - 1e-5)) / 2e-5], (chi, 1e-3), [0, 0], rtol=1e-8, atol=1e-10, max_step=0.02, dense_output=True)
    x, lnN = ray.y[0, -1] + 1e-3, -ray.y[1, -1]  # the other ray is the mirror image
    near = min(width(c, f_ * ray.sol(c)[0]) / width(c, 0) for c in np.linspace(0.05, chi, 60) for f_ in (0, 0.5, 0.8, 1))
    return math.sin(chi) * math.exp(lnN) / x, near


def cloud():
    c = [(10 ** rng.uniform(-1.2, 1.3), rng.uniform(0, 1), rng.uniform(0, 0.5), rng.uniform(0.05, 0.5), rng.uniform(0.05, 0.5), rng.uniform(-1, 1)) for _ in range(rng.integers(1, 4))]
    return lambda t, x: sum(a * np.exp(-(((t - t0 - be * x) / wt) ** 2) - ((x - x0) / wx) ** 2) for a, t0, x0, wt, wx, be in c)


def solve(n, sig, pt):
    """(r^2)_uv = -E/2 + 4 pi r^2 s E, om_uv = -r_uv/r - 2 pi E p_t, E = exp(2 om); marching away from the axis."""
    h = 1 / n
    rr, oo = np.full((n + 1, n + 1), np.nan), np.full((n + 1, n + 1), np.nan)
    A = [np.zeros(n + 1)]
    O_ = [np.zeros(n + 1)]
    rr[range(n + 1), range(n + 1)] = oo[range(n + 1), range(n + 1)] = 0
    for d in range(1, n + 1):
        i = np.arange(n + 1 - d)
        if d <= 6:
            tt, x = (i + d / 2) * h, d * h / 2
            s0, p0 = sig(tt, 0), pt(tt, 0)
            Rn, On = x * x + 8 * math.pi / 9 * (p0 - s0) * x**4, 4 * math.pi / 3 * (s0 + 2 * p0) * x * x
        else:
            tc, xc = (i + d / 2) * h, (d - 1) * h / 2
            S, T = sig(tc, xc), pt(tc, xc)
            ip, jm, dg = A[-1][1:], A[-1][:-1], A[-2][1:-1]
            oi, oj, od = O_[-1][1:], O_[-1][:-1], O_[-2][1:-1]
            Rn, On = ip + jm - dg + h * h / 2, oi + oj - od
            for _ in range(9):
                q, r1, r2, r3 = np.sqrt(np.maximum(Rn, 1e-30)), np.sqrt(ip), np.sqrt(jm), np.sqrt(dg)
                rc, E = (q + r1 + r2 + r3) / 4, np.exp((On + oi + oj + od) / 2)
                ru, rv = (r1 - q + r3 - r2) / 2 / h, (q - r2 + r1 - r3) / 2 / h
                F = -E / 2 + 4 * math.pi * rc**2 * S * E
                ruv = (F - 2 * ru * rv) / (2 * rc)
                Rn, On = ip + jm - dg - h * h * F, oi + oj - od + h * h * (ruv / rc + 2 * math.pi * E * T)
            Rn = np.where(Rn > 0, Rn, np.nan)
        A.append(Rn)
        O_.append(On)
        rr[i, i + d], oo[i, i + d] = np.sqrt(Rn), On
    return rr, oo


def fields(sig, pt, n):
    (r1, o1), (r2, o2) = solve(n, sig, pt), solve(2 * n, sig, pt)
    return (4 * r2[::2, ::2] - r1) / 3, (4 * o2[::2, ::2] - o1) / 3, r1  # r and ln N; the scheme is of second order


def look(sig, pt, n=100):
    """events whose whole triangle is regular, has r growing outwards and no negative energy along light rays, except in the strip x < 0.03 next to the clock (tau = 1), which is not examined.
    Returns their number and the least r N/x - 1, the least ratio of r N - x to its first-order value (from the same sources, 1000 times weaker) where the latter exceeds 0.003 x, the largest 2m/r and the largest x"""
    with np.errstate(all="ignore"):
        R, O, r1 = fields(sig, pt, n)
        e = np.arange(n + 1) / n
        U, V = np.meshgrid(e, e, indexing="ij")
        x, h = (V - U) / 2, 1 / n
        E = np.exp(2 * O)
        d1 = lambda Z, ax: (np.roll(Z, -1, ax) - np.roll(Z, 1, ax)) / 2 / h  # noqa: E731
        d2 = lambda Z, ax: (np.roll(Z, -1, ax) - 2 * Z + np.roll(Z, 1, ax)) / h**2  # noqa: E731
        Tu, Tv = (-(d2(R, ax) - 2 * d1(R, ax) * d1(O, ax)) / (4 * math.pi * R) / E for ax in (0, 1))
        good = np.isfinite(Tu) & np.isfinite(Tv) & (r1 > 0.02 * x) & (abs(O) < 5) & (np.minimum(Tu, Tv) > -1e-3) & (d1(R, 1) > 0) & (d1(R, 0) < 0)
        good[:, -1] = good[0] = False
        good |= (x < 0.03) & (x >= 0)
        for d in range(1, n + 1):
            i = np.arange(n + 1 - d)
            good[i, i + d] &= good[i + 1, i + d] & good[i, i + d - 1]
        K = good & (x >= 0.03)
        K &= (np.arange(n + 1)[None, :] < n - 1) & (np.arange(n + 1)[:, None] > 1) & np.roll(K, -1, 1) & np.roll(K, 1, 0)
        if not K.any():
            return None
        q = np.where(x > 0, x, 1)
        Y = R * np.exp(O) / q - 1
        R3, O3, _ = fields(lambda t, y: sig(t, y) / 1000, lambda t, y: pt(t, y) / 1000, n)
        first = 1000 * (R3 * np.exp(O3) / q - 1)
        big = K & (first > 0.003)
        mass = 1 + 4 * d1(R, 0) * d1(R, 1) / E  # 2m/r
    return K.sum(), Y[K].min(), min((Y / np.where(first == 0, 1, first))[big], default=9), mass[K].max(), x[K].max()


def weak(n=200):
    """Corollary 5: the event-by-event form of Theorem 1, Eq. (30), from Eq. (10), and against the field equations with a weak source"""
    r, t, p, q = sp.symbols("r t p q", positive=True)
    l, rp, rm = (q - p) / 2, (r + t - p) / 2, (r - t + q) / 2
    f = lambda y: (l**3 / y - y**2) / 6  # noqa: E731
    g = lambda y: (l**3 * sp.log(l / y) - (l**3 - y**3) / 3) / 6  # noqa: E731
    Ph = l / 4 * (1 / r - 1 / l + l / 2 * ((1 / rp - 1 / l) ** 2 + (1 / rm - 1 / l) ** 2))
    Qh = l / (2 * r) * (sp.log(l / r) - sp.Rational(1, 2) + sum(l / y / 2 - sp.log(l / y) for y in (rp, rm)))
    for F, H in ((f(r) - f(rp) - f(rm), Ph), (2 / r * (g(r) - g(rp) - g(rm)), Qh)):
        assert sp.simplify(-sp.diff(F, p, q) - H) == 0
    eps = 1e-4
    s = lambda T, x: eps * np.exp(-(((T - 0.45) / 0.2) ** 2) - (x / 0.25) ** 2) * (1 + 3 * x * x)  # noqa: E731
    w = lambda T, x: eps / 2 * np.exp(-(((T - 0.6) / 0.25) ** 2)) * sum(np.exp(-(((x + e * 0.2) / 0.2) ** 2)) for e in (1, -1))  # noqa: E731
    (R1, O1), (R2, O2) = solve(n, s, w), solve(2 * n, s, w)
    y = (4 * R2[::2, ::2] * np.exp(O2[::2, ::2]) - R1 * np.exp(O1)) / 3
    K1, K2 = sp.lambdify((p, q, t, r), Ph), sp.lambdify((p, q, t, r), Qh)
    G, W = np.polynomial.legendre.leggauss(80)
    worst = 0
    for a, b in ((0, n), (n // 5, 9 * n // 10), (n // 10, 3 * n // 5)):
        A, B, X, tot = a / n, b / n, (b - a) / n / 2, 0
        for ri, wi in zip((G + 1) / 2 * X, W / 2 * X):
            T = (A + B) / 2 + (X - ri) * G
            tot += wi * np.sum(W * (X - ri) * 4 * math.pi * ri**2 * 2 * (K1(A, B, T, ri) * s(T, ri) + K2(A, B, T, ri) * w(T, ri)))
        worst = max(worst, abs(2 / X * tot / (y[a, b] - X) - 1))
    print("E. weak fields: Eq. (30) follows from Eq. (10); against the field equations with a source of strength %.0e: difference %.0e" % (eps, worst))
    assert worst < 5e-4


def matter(seed):
    global rng
    rng = np.random.default_rng(seed)
    out = []
    zero = lambda t, x: 0 * (t + x)  # noqa: E731
    for _ in range(60):  # 60 pairs of random sources for each of four seeds
        s1, p1 = cloud(), cloud()
        for name, sg, pp in (("no transverse pressure", s1, zero), ("transverse pressure only", zero, p1), ("both", s1, p1), ("transverse tension", s1, lambda t, x: -p1(t, x))):
            y = look(sg, pp)
            if y:
                out.append((name, *y))
    return out


if __name__ == "__main__":
    static_bodies()
    step_four()
    weak()
    v = [balls(T) for T in (2.0, 2.8, 2.95, math.pi)]
    with Pool(4) as pool:
        a, b = pool.map_async(dust, (1, 2)), pool.map_async(matter, (1, 2, 3, 4), chunksize=1)
        a, b = np.vstack(a.get()), sum(b.get(), [])
    print("   %d events in inhomogeneous dust, 2m/r up to %.2f: K from %.1e to %.2f, largest difference from the sum over the shells %.1e" % (len(a), a[:, 4].max(), a[:, 0].min(), a[:, 0].max(), abs(a[:, 0] - a[:, 1]).max()))
    assert abs(a[:, 0] - a[:, 1]).max() < 6e-3 and a[:, 2].min() >= 0 and a[:, 0].min() > -1e-4
    print("C. two balls and a shell, tau/r_max = 2, 2.8, 2.95, pi: V/V0 = %.4f %.4f %.4f %.4f" % tuple(v))
    assert abs(v[0] - 1) < 1e-9 and abs(v[1] - 0.985) < 5e-4 and abs(v[2] - 0.9597) < 5e-4 and abs(v[3] - 256 / 3 / math.pi**4) < 3e-3
    q = [order(T) for T in np.linspace(2.05, 2.956, 40)]
    print("   causal geodesics from p in the second ball, tau up to 2.956 r_max: least distance of neighbours (per step 1/n of the crossing time) %.3f > 0, they do not meet the shell again (%.0e)" % (min(x[0] for x in q), min(x[1] for x in q)))
    assert min(x[0] for x in q) > 0.01 and min(x[1] for x in q) > -1e-9
    for chi, want in ((2.6, 0.946), (2.7, 0.873)):
        q = beyond_largest_sphere(chi)
        print("   smooth closed dust, event at r = sin %.1f beyond the largest sphere: r N/x = %.4f, shells do not cross (least relative distance %.2f)" % (chi, *q))
        assert abs(q[0] - want) < 1e-3 and q[1] > 0.05
    print("D. random matter with r growing outwards (energy along light rays not negative), 240 pairs of sources")
    keep = [q for q in b if q[0] != "transverse tension"]
    for name in sorted({q[0] for q in b}):
        ys = [q for q in b if q[0] == name]
        print("   %-26s %3d solutions with such events, least r N/x - 1 = %+.1e, least (r N - x)/first order = %.2f" % (name, len(ys), min(q[2] for q in ys), min(q[3] for q in ys)))
        assert (min(q[2] for q in ys) < -0.01) if name == "transverse tension" else (min(q[2] for q in ys) > -1e-6)
    m, x = (np.array([q[i] for q in keep]) for i in (4, 5))
    print("   without tension: %d of 720 solutions, %d events, no exception; largest 2Gm/r of a solution: median %.2f; largest x/tau: median %.2f, maximum %.2f" % (len(keep), sum(q[1] for q in keep), np.median(m), np.median(x), x.max()))
    assert len(keep) > 700 and min(q[3] for q in keep) > 0
    r, o = solve(400, lambda t, x: 95 * np.exp(-(((t - 0.5) / 0.1) ** 2) - (x / 0.05) ** 2), lambda t, x: 0 * (t + x))
    low = math.exp(o[0, 400]) * r[0, 400] / 0.5
    slope = 400 * np.nanmin(np.r_[(r[:-1] - r[1:]).ravel(), (r[:, 1:] - r[:, :-1]).ravel()])
    print("   negative energy along light rays: r grows outwards everywhere (least slope %.3f), r N/x = %.3f" % (slope, low))
    assert low < 0.8 and slope > 0
