"""The eight figures of the paper, from its formulas. Needs LaTeX. Run: python3 make_figures.py"""
import math
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402

BLUE, ORANGE, GRAY, INK = "#1f5fa8", "#c8571b", "#6b6b6b", "#111111"
plt.rcParams.update({"text.usetex": True, "text.latex.preamble": r"\usepackage{amsmath,amssymb}", "font.family": "serif", "font.size": 8,
                     "axes.linewidth": 0.5, "axes.edgecolor": INK, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
                     "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.6, "ytick.minor.size": 1.6, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
                     "lines.linewidth": 1.1, "lines.solid_capstyle": "round", "legend.frameon": False, "legend.handlelength": 1.8, "pdf.fonttype": 42})
W = 3.37  # column width
f = lambda r: (1 / r - r * r) / 6  # d = 4, L = 1
g = lambda r: (-np.log(r) - (1 - r**3) / 3) / 6
P = lambda t, r: f(r) - f((1 + r + t) / 2) - f((1 + r - t) / 2)
Q = lambda t, r: 2 * (g(r) - g((1 + r + t) / 2) - g((1 + r - t) / 2)) / r
x, w = np.polynomial.legendre.leggauss(200)
closed = lambda b: 2 * (1 / (6 * b) - 1 / 18 - b * b / 6 + b**3 / 18 + math.log(b) / 3)  # Eq. (12) in units 8 pi G M L^3


def save(fig, name, both=False):
    for _ in range(4 if name != "interval" else 0):  # the saved width is the column width, so that all letters have their true size
        k = (3.0 if both else 3.404) / (fig.get_tightbbox().width + 0.03)
        fig.set_size_inches(fig.get_figwidth() * k, fig.get_figheight() * (k if both else 1))
    fig.savefig(f"fig_{name}.pdf", bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)


# 1. the interval
fig, ax = plt.subplots(figsize=(W * 0.84, W * 0.76))
ax.fill([0, 1, 0, -1], [-1, 0, 1, 0], color="#dfe9f5", lw=0)
arrow = dict(arrowstyle="-|>,head_width=0.12,head_length=0.3", lw=0.5, color=GRAY)
ax.annotate("", (1.45, 0), (-1.5, 0), arrowprops=arrow, zorder=1)
ax.annotate("", (0, 1.45), (0, 1.0), arrowprops=arrow, zorder=1)
ax.plot([0, 0], [-1.36, -1.0], color=GRAY, lw=0.5, zorder=1)
ax.plot([0, 1, 0, -1, 0], [-1, 0, 1, 0, -1], color=INK, lw=0.9)
ax.plot([0, 0], [-1, 1], color=INK, lw=1.7, zorder=3)
s = np.linspace(-1.22, 1.22, 9)
ax.plot(0.40 + 0.25 * s, s, color=BLUE, lw=1.6, zorder=4)
ax.plot(-1.24 + 0.16 * s, s, color=ORANGE, lw=1.6, ls=(0, (4, 2)), zorder=4)
ax.plot([0, 0], [-1, 1], "o", color=INK, ms=3.6, zorder=5)
for a, b, t, k in ((1.47, -0.02, "$x$", dict(ha="left")), (0.05, 1.45, "$t$", dict(ha="left")), (-0.09, 1.09, "$q$", dict(ha="right")), (-0.09, -1.11, "$p$", dict(ha="right")),
                   (1.03, -0.12, "$L$", dict(ha="left")), (-0.06, 0.24, "clock", dict(ha="right")), (0.76, 1.12, "enlarges $V$", dict(ha="left")), (-1.40, 1.36, "no effect", dict(ha="left")),
                   (-0.66, 0.52, "cone of $q$", dict(ha="center", rotation=45, fontsize=7)), (-0.66, -0.52, "cone of $p$", dict(ha="center", rotation=-45, fontsize=7))):
    ax.text(a, b, t, **{"va": "center", "fontsize": 8, "color": INK, **k})
ax.set_xlim(-1.56, 1.60); ax.set_ylim(-1.40, 1.50); ax.set_aspect("equal"); ax.axis("off")
save(fig, "interval")

# 2. the three contributions for a mass at rest, Newtonian field h_tt = h_xx = h_yy = h_zz = 2 G M / distance; units 16 pi G M L^3
bs = np.linspace(0.16, 1.8, 400)
rr, wr = (x + 1) / 2, w / 2


def parts(b):
    m = 1 / np.maximum(rr, b)  # mean of 1/distance over a sphere
    split = [(0.0, min(b, 1.0)), (min(b, 1.0), 1.0)]
    vol = cone = 0.0
    for lo, hi in split:
        r = lo + (hi - lo) * rr
        m = 1 / np.maximum(r, b)
        vol += (hi - lo) * np.sum(wr * (1 - r) * r * r * m)
        cone -= (hi - lo) * np.sum(wr * (1 - r**3) / 3 * m)
    return vol, cone, 1 / (6 * b)


T = 2 * np.array([parts(b) for b in bs])  # units 8 pi G M L^3
assert max(abs(T[i].sum() - (closed(b) if b < 1 else 0)) for i, b in enumerate(bs)) < 1e-10
fig, ax = plt.subplots(figsize=(W, W * 0.54))
ax.axvspan(1, 1.8, color="#f1f1f1", lw=0); ax.axhline(0, color=GRAY, lw=0.4)
ax.plot(bs, T[:, 0], color=INK, lw=1.0, ls=(0, (4, 2)), label="volume element"); ax.plot(bs, T[:, 1], color=GRAY, lw=1.3, ls=(0, (1.1, 1.3)), label="light cones")
ax.plot(bs, T[:, 2], color=ORANGE, lw=1.1, label="time on the clock"); ax.plot(bs, T.sum(1), color=BLUE, lw=2.0, label="sum")
ax.legend(loc="upper right", borderaxespad=0.6, handlelength=2.0, labelspacing=0.35)
ax.set_xlim(0.16, 1.8); ax.set_ylim(-1.8, 2.0); ax.set_xticks([0.5, 1, 1.5], ["$0.5$", "$1$", "$1.5$"]); ax.set_yticks([-1, 0, 1, 2], ["$-1$", "$0$", "$1$", "$2$"])
ax.set_xlabel("distance of the mass from the clock, $b/L$"); ax.set_ylabel(r"$\delta V/(8\pi GML^3)$")
for a, t in ((0.58, "mass inside the interval"), (1.40, "mass outside")):
    ax.text(a, 2.18, t, ha="center", va="center", fontsize=7.5)
save(fig, "cancellation")

# 3. the two weights
fig, axs = plt.subplots(1, 2, figsize=(W, W * 0.76), sharey=True)
r, t = np.meshgrid(np.linspace(0.004, 1, 700), np.linspace(-1, 1, 801))
inside = r + abs(t) < 0.9995
cm = LinearSegmentedColormap.from_list("b", ["#dbe8f6", "#b3cfeb", "#84aeda", "#4d86c4", "#235a98", "#0f2f57"])
cm.set_under("white")
lev = np.array([1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1, 3, 10])
for ax, F, name in ((axs[0], P, "(a) $P/L^2$"), (axs[1], Q, "(b) $Q/L^2$")):
    with np.errstate(all="ignore"):
        z = np.where(inside, F(t, r), np.nan)
    assert np.nanmin(z) > -1e-9
    shade = ax.contourf(r, t, np.clip(z, 1e-12, None), levels=lev, cmap=cm, norm=LogNorm(1e-3, 10), extend="both")
    ax.contour(r, t, z, levels=lev[1:], colors="white", linewidths=0.3)
    ax.plot([0, 1, 0], [-1, 0, 1], color=INK, lw=0.9, clip_on=False)
    ax.set_title(name, fontsize=8, pad=3.5); ax.set_xlabel("$r/L$"); ax.set_xlim(0, 1.08); ax.set_ylim(-1.06, 1.06); ax.set_aspect("equal"); ax.set_xticks([0, 0.5, 1], ["$0$", "$0.5$", "$1$"])
axs[0].set_ylabel("$t/L$"); axs[0].set_yticks([-1, 0, 1], ["$-1$", "$0$", "$1$"])
fig.subplots_adjust(wspace=0.12, right=0.86)
fig.canvas.draw()
bar = fig.colorbar(shade, cax=fig.add_axes([0.885, axs[0].get_position().y0, 0.026, axs[0].get_position().height]), ticks=[1e-3, 1e-2, 0.1, 1, 10], extendfrac=0.05)
bar.ax.set_yticklabels(["$10^{-3}$", "$10^{-2}$", "$10^{-1}$", "$1$", "$10$"]); bar.ax.tick_params(size=2, width=0.4, right=True, left=False, labelsize=7); bar.outline.set_linewidth(0.4); bar.ax.minorticks_off()
save(fig, "weights", both=True)


# 4. particles, a string, a wall
def particle(b, v):  # closest to the clock at t = 0; units 8 pi G E L^3
    te = (1 - b * b) / (1 + math.sqrt(1 - (1 - v * v) * (1 - b * b)))  # b^2 + v^2 t^2 = (1 - t)^2
    tt = te * x
    r_ = np.sqrt(b * b + v * v * tt * tt)
    vr = v * v * tt / r_
    return te * np.sum(w * (P(tt, r_) * (1 - vr**2) + Q(tt, r_) * (v * v - vr**2)))


def static(b, kind):  # string or wall at the distance b, units 8 pi G mu L^4 and 8 pi G sigma L^5
    m = math.sqrt(1 - b * b)
    tot = 0.0
    for a, wa in zip((x + 1) / 2 * m, w / 2 * m):
        r_ = math.hypot(a, b)
        c = (a / r_) ** 2
        tt = (1 - r_) * x
        i1, i2 = (1 - r_) * np.sum(w * P(tt, r_)), (1 - r_) * np.sum(w * Q(tt, r_))
        tot += wa * (2 * (i1 * (1 + c) - i2 * (1 - c)) if kind == "string" else 2 * math.pi * a * (i1 * (1 + c) - i2 * (2 - c)))
    return tot


assert abs(particle(0.4, 0.0) - closed(0.4)) < 1e-9
assert abs(static(0.3, "string") + 0.105) < 1e-3 and abs(static(0.3, "wall") + math.pi * 0.7**4 * 3.6 / 15) < 1e-3
fig, axs = plt.subplots(1, 2, figsize=(W, W * 0.60))
b = np.r_[np.linspace(0.04, 0.95, 300), 1 - np.geomspace(0.05, 0.004, 100)]
for v, ls, c in ((0.0, "-", "#0f2f57"), (0.6, (0, (5, 1.6)), "#2f7fd0"), (1.0, (0, (1.2, 1.3)), ORANGE)):
    axs[0].plot(b, [particle(q, v) for q in b], ls=ls, color=c, label=f"$v={v:g}$")
axs[0].set_yscale("log"); axs[0].set_ylim(1e-6, 30); axs[0].set_yticks([1e-6, 1e-4, 1e-2, 1], ["$10^{-6}$", "$10^{-4}$", "$10^{-2}$", "$1$"]); axs[0].yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
axs[0].legend(loc="lower left", bbox_to_anchor=(0.0, 0.07), borderaxespad=0.2); axs[0].set_ylabel(r"$\delta V/(8\pi G\mathcal{E}L^3)$")
bt = b[::4]
axs[1].plot(bt, [static(q, "string") for q in bt], color="#0f2f57", label=r"$8\pi G\mu L^4$ (string)"); axs[1].plot(bt, [static(q, "wall") for q in bt], color="#2f7fd0", ls=(0, (5, 1.6)), label=r"$8\pi G\sigma L^5$ (wall)")
axs[1].plot([1, 1.4], [0, 0], color="#0f2f57"); axs[1].plot([1, 1.4], [0, 0], color="#2f7fd0", ls=(0, (5, 1.6))); axs[1].axhline(0, color=GRAY, lw=0.4, zorder=0); axs[1].set_ylim(-0.74, 0.1); axs[1].legend(loc="lower right", borderaxespad=0.3, title=r"$\delta V$ in units of", title_fontsize=7, handlelength=1.5, handletextpad=0.5)
axs[1].yaxis.tick_right(); axs[1].yaxis.set_ticks_position("both"); axs[1].tick_params(labelleft=False, labelright=True); axs[1].set_yticks([-0.6, -0.4, -0.2, 0], ["$-0.6$", "$-0.4$", "$-0.2$", "$0$"])
axs[1].yaxis.set_label_position("right"); axs[1].set_ylabel(r"$\delta V$", labelpad=3)
for a_, tag, title in ((axs[0], "a", "particle"), (axs[1], "b", "tension")):
    a_.axvline(1, ymin=0 if tag == "a" else 0.33, color=GRAY, lw=0.5, ls=":", zorder=0); a_.set_xlim(0, 1.4); a_.set_xticks([0, 0.5, 1], ["$0$", "$0.5$", "$1$"]); a_.set_xlabel("$b/L$")
    a_.text(1.2, 0.5, "zero", transform=a_.get_xaxis_transform(), rotation=90, ha="center", va="center", fontsize=7.5, color=INK) if tag == "a" else None
    a_.set_title(f"({tag}) {title}", fontsize=8, pad=3.5)
fig.subplots_adjust(wspace=0.10)
save(fig, "sources")


# 5. plane waves, U = 1
def ratio(h):  # exact V/V0 for H = h(u) diag(1, -1), 200 Gauss points
    u, wu = (x + 1) / 2, w / 2
    inv = 1.0
    for sg in (1, -1):
        up = solve_ivp(lambda z, y: [y[1], sg * h(z) * y[0]], (0, 1), [0, 1], t_eval=u, rtol=1e-9, atol=1e-12, method="DOP853").y
        dn = solve_ivp(lambda z, y: [y[1], sg * h(1 - z) * y[0]], (0, 1), [0, 1], t_eval=1 - u[::-1], rtol=1e-9, atol=1e-12, method="DOP853").y[:, ::-1]
        inv = inv * (up[1] / up[0] + dn[1] / dn[0])
    return 6 * np.sum(wu / np.sqrt(inv))


light = lambda q: 3 * (1 - q / np.tan(q)) / q**2


def fast(q, N):  # gamma = a sin(2 pi N u) with a^2 (2 pi N)^2 / 8 = q^2
    k = 2 * math.pi * N
    a = math.sqrt(8) * q / k
    return ratio(lambda z: -0.5 * a * k * k * math.sin(k * z))


assert abs(ratio(lambda z: 0.5) - 1 - 0.25 / 252) < 1e-5 and abs(fast(1.0, 32) / light(1.0) - 1) < 1e-3
fig, axs = plt.subplots(1, 2, figsize=(W, W * 0.54), sharey=True)
q = np.linspace(0.02, 2.81, 200)
axs[0].plot(q, light(q), color=BLUE, label="light, Eq.~(20)")
for N, mk, fc, pts in ((8, "o", "white", (0.5, 1.4, 2.0, 2.45)), (32, "s", ORANGE, (0.95, 1.7, 2.25, 2.6))):
    axs[0].plot(pts, [fast(p_, N) for p_ in pts], mk, color=ORANGE, mfc=fc, ms=3.4, mew=0.8, label=f"wave, {N} oscillations", zorder=3)
axs[0].set_xlabel(r"$\vartheta$"); axs[0].set_ylabel("$V/V_0$"); axs[0].legend(loc="upper left", borderaxespad=0.2, handlelength=1.1, handletextpad=0.35, borderpad=0.2)
kk = np.r_[np.linspace(0.05, 2.9, 70), np.linspace(2.92, 3.125, 40)]
axs[1].plot(kk, [ratio(lambda z, k=k: k * k) for k in kk], color=ORANGE, label="exact"); axs[1].plot(kk, 1 + kk**4 / 252, color=GRAY, lw=0.9, ls=(0, (4, 1.6)), label="Eq.~(14)")
axs[1].set_xlabel("$kU$"); axs[1].legend(loc="upper left", borderaxespad=0.3)
for a_, tag in zip(axs, "ab"):
    a_.axhline(1, color=GRAY, lw=0.4, zorder=0); a_.axvline(math.pi, color=GRAY, lw=0.5, ls=":"); a_.set_xlim(0, 3.3); a_.set_ylim(0.85, 3.45)
    a_.set_xticks([0, 1, 2, math.pi], ["$0$", "$1$", "$2$", r"$\pi$"]); a_.set_yticks([1, 2, 3], ["$1$", "$2$", "$3$"])
axs[0].set_title("(a) averaged energy", fontsize=8, pad=3.5); axs[1].set_title("(b) constant profile", fontsize=8, pad=3.5)
fig.subplots_adjust(wspace=0.08)
save(fig, "waves")


# 6. expanding universes, from the beginning
uu, uw = np.polynomial.legendre.leggauss(400)


def from_start(a_):  # a on conformal time 0 <= s <= 1
    s1, w1 = (uu + 1) / 4, uw / 4  # first half
    s2, w2 = s1 + 0.5, w1
    k = lambda s: (2 * np.minimum(s, 1 - s)) ** 3
    return 2 * (np.sum(w1 * k(s1) * a_(s1) ** 4) + np.sum(w2 * k(s2) * a_(s2) ** 4)) / (0.5 * (np.sum(w1 * a_(s1)) + np.sum(w2 * a_(s2))) ** 4)


assert abs(from_start(lambda s: s) - 99 / 70) < 1e-10 and abs(from_start(lambda s: s**2) - 17829 / 14080) < 1e-10
wv = np.linspace(-0.305, 1, 140)
rv = [from_start(lambda s, w_=w_: s ** (2 / (1 + 3 * w_))) for w_ in wv]
Om, Or = 0.315, 9.2e-5
rate = lambda a_: np.sqrt(Or + Om * a_ + (1 - Om - Or) * a_**4)
grid = np.r_[0, np.geomspace(1e-9, 6, 40000)]
mid = (grid[1:] + grid[:-1]) / 2
eta = np.r_[0, np.cumsum(np.diff(grid) / rate(mid))]
age = np.r_[0, np.cumsum(np.diff(grid) * mid / rate(mid))]
av = np.geomspace(3e-6, 3, 120)
uv = [from_start(lambda s, e_=np.interp(a_, grid, eta): np.interp(s * e_, eta, grid)) for a_ in av]
tv = np.interp(av, grid, age) / np.interp(1.0, grid, age)
now = np.interp(1.0, av, uv)
assert abs(now - 1.112) < 2e-3
fig, axs = plt.subplots(1, 2, figsize=(W, W * 0.54), sharey=True)
axs[0].axvspan(0, 1, color="#e9f0f8", lw=0, zorder=0)
axs[0].plot(wv, rv, color=BLUE); axs[0].plot([0, 1 / 3], [17829 / 14080, 99 / 70], "o", color=BLUE, ms=3.4)
axs[0].text(0.05, 1.215, "dust", fontsize=7.5, va="center"); axs[0].text(0.36, 1.452, "radiation", fontsize=7.5, va="center")
axs[0].set_xlim(-1 / 3, 1); axs[0].set_xticks([-1 / 3, 0, 1 / 3, 1], [r"$-\frac{1}{3}$", "$0$", r"$\frac{1}{3}$", "$1$"]); axs[0].set_xlabel("$w$"); axs[0].set_ylabel("$V/V_0$")
axs[1].plot(tv, uv, color=BLUE); axs[1].plot([1], [now], "o", color=ORANGE, ms=3.8, zorder=4); axs[1].text(0.62, now - 0.045, "today", fontsize=7.5, ha="right", va="center")
axs[1].set_xscale("log"); axs[1].set_xlim(1e-8, 6); axs[1].set_xticks([1e-6, 1e-3, 1], ["$10^{-6}$", "$10^{-3}$", "$1$"]); axs[1].xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); axs[1].set_xlabel("age / present age")
for a_ in axs:
    a_.axhline(1, color=GRAY, lw=0.4, zorder=1); a_.set_ylim(0.68, 1.55); a_.set_yticks([0.8, 1, 1.2, 1.4], ["$0.8$", "$1$", "$1.2$", "$1.4$"])
axs[0].set_title(r"(a) pressure $w\rho$", fontsize=8, pad=3.5); axs[1].set_title("(b) our universe", fontsize=8, pad=3.5)
fig.subplots_adjust(wspace=0.08)
save(fig, "universe")

# 7. the radar, and two flat balls joined along a shell
fig, axs = plt.subplots(1, 2, figsize=(W, W * 0.60), gridspec_kw=dict(width_ratios=[0.74, 1]))
ax = axs[0]
ax.fill([0, 0.62, 0], [-0.44, 0.18, 0.80], color="#dfe9f5", lw=0)
ax.plot([0, 1, 0], [-1, 0, 1], color=GRAY, lw=0.6, ls=(0, (4, 2)))
ax.plot([0, 0], [-1.15, 1.15], color=INK, lw=1.4)
for (x0, y0), (x1, y1) in (((0, -0.44), (0.62, 0.18)), ((0.62, 0.18), (0, 0.80))):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>,head_width=0.13,head_length=0.32", lw=1.2, color=ORANGE, shrinkA=0, shrinkB=1.5))
ax.plot([0, 0], [-1, 1], "o", color=INK, ms=3.0); ax.plot([0, 0], [-0.44, 0.80], "o", color=ORANGE, ms=2.8, zorder=4); ax.plot([0.62], [0.18], "o", color=BLUE, ms=3.4, zorder=5)
for a, b, s_, k in ((-0.08, -1, "$p$", "right"), (-0.08, 1, "$q$", "right"), (-0.08, -0.44, "$u$", "right"), (-0.08, 0.80, "$v$", "right"), (0.42, 0.18, "$O$", "center"), (-0.08, 0.16, "clock", "right")):
    ax.text(a, b, s_, ha=k, va="center", fontsize=8)
ax.set_xlim(-0.52, 1.08); ax.set_ylim(-1.2, 1.2); ax.set_aspect("equal"); ax.axis("off"); ax.set_title("(a)", fontsize=8, pad=2)
ax = axs[1]
ax.plot([-1, 1], [0.42, 0.42], color=INK, lw=1.2); ax.plot([-1, 1], [-0.42, -0.42], color=INK, lw=1.2)
th = np.linspace(-math.pi / 2, math.pi / 2, 60)
for sg in (1, -1):
    ax.plot(sg * (1 + 0.13 * np.cos(th)), 0.42 * np.sin(th), color=ORANGE, lw=2.6)
ax.plot([0], [0.42], "o", color=INK, ms=3.6); ax.plot([0], [-0.42], "o", color=INK, mfc="white", ms=3.6)
arr = dict(arrowstyle="-|>,head_width=0.12,head_length=0.3", lw=0.9, color=BLUE, shrinkA=0, shrinkB=0)
ax.annotate("", (0.86, 0.22), (0.10, 0.22), arrowprops=arr); ax.annotate("", (0.10, -0.22), (0.86, -0.22), arrowprops=arr)
for a, b, s_, k in ((0, 0.60, "clock", "center"), (-0.50, 0.22, "ball 1", "center"), (-0.50, -0.22, "ball 2", "center"), (0.48, 0.07, "$r$ grows", "center"), (0.48, -0.08, "$r$ shrinks", "center"), (1.16, -0.60, "shell", "right"), (-0.12, -0.61, "opposite centre", "center")):
    ax.text(a, b, s_, ha=k, va="center", fontsize=7.5)
ax.set_xlim(-1.2, 1.2); ax.set_ylim(-0.95, 0.95); ax.set_aspect("equal"); ax.axis("off"); ax.set_title("(b)", fontsize=8, pad=2)
fig.subplots_adjust(wspace=0.04)
save(fig, "radar")


# 8. strong fields
def star(M, taus, n=60001):  # radius 1, constant density, clock at the centre
    r_ = np.linspace(0, 40, n)
    s1 = math.sqrt(1 - 2 * M)
    h = np.sqrt(np.where(r_ < 1, 1 - 2 * M * r_**2, 1 - 2 * M / np.maximum(r_, 1)))
    N_ = np.where(r_ < 1, (3 * s1 - h) / 2, h) / ((3 * s1 - 1) / 2)
    dx = 1 / (N_ * h)
    x_ = np.r_[0, np.cumsum((dx[1:] + dx[:-1]) / 2 * r_[1])]
    y2 = (r_ * N_) ** 2
    assert (r_ * N_ >= x_ - 1e-9).all()
    I0, I1 = (np.r_[0, np.cumsum((q_[1:] + q_[:-1]) / 2 * np.diff(x_))] for q_ in (y2, y2 * x_))
    return [12 * (np.interp(T / 2, x_, I0) * T / 2 - np.interp(T / 2, x_, I1)) / (T / 2) ** 4 for T in taus]


def balls(T, n=700):  # two flat balls and a shell, lengths in units of R_m; r2 < 0: beyond the opposite centre, counted already
    g_, w_ = np.polynomial.legendre.leggauss(n)
    U = g_ * T / 2

    def root(F):
        a, b_ = np.full(n, -1.5707), np.full(n, 1.5707)
        for _ in range(50):
            c = (a + b_) / 2
            a, b_ = np.where(F(c) < 0, c, a), np.where(F(c) < 0, b_, c)
        return a

    t1, t2 = root(lambda t_: t_ - np.cos(t_) - U)[:, None], root(lambda t_: t_ + np.cos(t_) - U)[None, :]
    X = (U[None, :] - U[:, None]) / 2
    r2 = (t1 + np.cos(t1) - t2 + np.cos(t2)) / 2
    y2 = np.where(t1 >= t2, X * X, np.maximum(r2, 0) ** 2 * np.exp(2 * np.arctanh(np.sin(t2)) - 2 * np.arctanh(np.sin(t1))))
    k = np.outer(w_, w_) * (X > 0)
    return np.sum(k * y2) / np.sum(k * X * X)


def closed_dust(T):  # a = cos^2(eta/2), interval symmetric about the largest extension
    lo, hi = 0.0, math.pi
    for _ in range(60):
        lo, hi = ((lo + hi) / 2, hi) if (lo + hi) / 2 + math.sin((lo + hi) / 2) < T else (lo, (lo + hi) / 2)
    s_ = lo / 2 * (x + 1)
    ball = lambda X: math.pi * (2 * X - np.sin(2 * X))
    return 2 * np.sum(w * lo / 2 * np.cos(s_ / 2) ** 8 * ball(lo - s_)) / (math.pi * T**4 / 24)


assert abs(balls(2.6) - 0.9967) < 2e-4 and abs(balls(2.8) - 0.985) < 5e-4 and abs(balls(2.0) - 1) < 1e-9 and abs(balls(math.pi, 1500) - 256 / 3 / math.pi**4) < 2e-3
fig, axs = plt.subplots(1, 2, figsize=(W, W * 0.56))
ts = np.linspace(0.05, 12, 200)
for M, c, ls in ((0.2, "#0f2f57", "-"), (0.1, "#2f7fd0", (0, (5, 1.6))), (0.05, ORANGE, (0, (1.2, 1.3)))):
    axs[0].plot(ts, star(M, ts), color=c, ls=ls, label="$%g$" % M)
axs[0].legend(loc="upper left", title="$GM/R$", title_fontsize=7, borderaxespad=0.3, handletextpad=0.5)
axs[0].set_xlim(0, 12); axs[0].set_xticks([0, 4, 8, 12], ["$0$", "$4$", "$8$", "$12$"]); axs[0].set_xlabel(r"$\tau/R$"); axs[0].set_ylabel("$V/V_0$"); axs[0].set_ylim(0.8, 4.2); axs[0].set_yticks([1, 2, 3, 4], ["$1$", "$2$", "$3$", "$4$"])
tb = np.linspace(1.5, math.pi, 110)
axs[1].plot(tb, [closed_dust(min(q_, 3.14)) for q_ in tb], color=BLUE); axs[1].plot(tb, [balls(q_) for q_ in tb], color=ORANGE)
axs[1].text(1.98, 1.105, "homogeneous", fontsize=7.5, ha="left"); axs[1].text(2.02, 0.955, "thin shell", fontsize=7.5, ha="center")
axs[1].set_xlim(1.5, 3.14); axs[1].set_xticks([2, 2.5, 3], ["$2$", "$2.5$", "$3$"]); axs[1].set_ylim(0.86, 1.32); axs[1].set_yticks([0.9, 1, 1.1, 1.2, 1.3], ["$0.9$", "$1$", "$1.1$", "$1.2$", "$1.3$"]); axs[1].set_xlabel(r"$\tau/R_{\mathrm{m}}$")
axs[1].yaxis.tick_right(); axs[1].yaxis.set_ticks_position("both"); axs[1].tick_params(labelleft=False, labelright=True)
for a_, tag in zip(axs, ("(a) centre of a star", "(b) closed universes")):
    a_.axhline(1, color=GRAY, lw=0.4, zorder=0); a_.set_title(tag, fontsize=8, pad=3.5)
fig.subplots_adjust(wspace=0.10)
save(fig, "strong")
print("balls:", [(q_, round(balls(q_), 4)) for q_ in (2.6, 2.8, 2.95, 3.08, math.pi)], "homogeneous:", round(closed_dust(2.6), 4), "star 0.2 at tau = 12 R:", round(star(0.2, [12])[0], 3))
