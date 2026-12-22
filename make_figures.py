"""The three figures of the paper, from the weights P and Q of Theorem 1. Needs LaTeX."""
import math
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

plt.rcParams.update({"text.usetex": True, "text.latex.preamble": r"\usepackage{amsmath,amssymb}", "font.family": "serif", "font.size": 8.5,
                     "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
                     "lines.linewidth": 1.0, "legend.frameon": False})
W = 3.35
f = lambda r: (1 / r - r * r) / 6  # d = 4, L = 1
g = lambda r: (-np.log(r) - (1 - r**3) / 3) / 6
P = lambda t, r: f(r) - f((1 + r + t) / 2) - f((1 + r - t) / 2)
Q = lambda t, r: 2 * (g(r) - g((1 + r + t) / 2) - g((1 + r - t) / 2)) / r

# 1. the interval, a path that crosses it and one that misses it
fig, ax = plt.subplots(figsize=(W * 0.82, 2.75))
ax.fill([0, 1, 0, -1], [-1, 0, 1, 0], color="0.9", lw=0)
ax.plot([0, 1, 0, -1, 0], [-1, 0, 1, 0, -1], color="black", lw=0.8)
ax.plot([0, 0], [-1, 1], color="black", lw=0.8, ls=(0, (1, 1.5)))
s = np.linspace(-1.25, 1.25, 50)
ax.plot(0.42 + 0.25 * s, s, color="black", lw=1.4)
ax.plot(-1.22 + 0.18 * s, s, color="0.45", lw=1.4, ls="--")
ax.plot([0, 0], [-1, 1], "o", color="black", ms=3)
for x, y, t, h in ((-0.07, 1.12, "$q$", "right"), (-0.07, -1.12, "$p$", "right"), (-0.06, 0.12, "clock", "right"), (0.74, 0.98, "enlarges", "left"), (-0.62, 0.86, "no effect", "center")):
    ax.text(x, y, t, ha=h, va="center", fontsize=8)
ax.set_xlim(-1.55, 1.5); ax.set_ylim(-1.35, 1.35); ax.set_aspect("equal")
ax.set_xlabel("$x/L$"); ax.set_ylabel("$t/L$"); ax.set_yticks([-1, 0, 1]); ax.set_xticks([-1, 0, 1])
fig.savefig("fig_interval.pdf", bbox_inches="tight", pad_inches=0.02)

# 2. the two weights
fig, axs = plt.subplots(1, 2, figsize=(W, 2.45), sharey=True)
r, t = np.meshgrid(np.linspace(0.004, 0.999, 500), np.linspace(-0.999, 0.999, 601))
inside = r + abs(t) < 0.9985
for ax, F, name in ((axs[0], P, "$P/L^2$"), (axs[1], Q, "$Q/L^2$")):
    with np.errstate(all="ignore"):
        z = np.where(inside, F(t, r), np.nan)
    assert np.nanmin(z) > -1e-9
    lev = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10]
    ax.contourf(r, t, z, levels=lev, cmap="Greys", norm=LogNorm(4e-4, 30), extend="both")
    ax.contour(r, t, z, levels=lev, colors="black", linewidths=0.35)
    for lv in (0.01, 0.1, 1):  # labels on the line t = 0
        rr = np.linspace(0.02, 0.98, 2000)
        ax.text(rr[np.argmin(abs(np.log(F(0.0, rr) / lv)))], 0, f"${lv:g}$", fontsize=6, ha="center", va="center", bbox=dict(fc="white", ec="none", pad=0.6))
    ax.plot([0, 1, 0], [-1, 0, 1], color="black", lw=0.8)
    ax.set_title(name, fontsize=8.5, pad=3); ax.set_xlabel("$r/L$"); ax.set_xlim(0, 1.02); ax.set_ylim(-1.03, 1.03); ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
axs[0].set_ylabel("$t/L$"); axs[0].set_yticks([-1, 0, 1])
fig.subplots_adjust(wspace=0.12)
fig.savefig("fig_weights.pdf", bbox_inches="tight", pad_inches=0.02)

# 3. particles, a string, a wall
x, w = np.polynomial.legendre.leggauss(200)


def particle(b, v):  # closest to the clock at t = 0; in units 8 pi G E L^3
    te = (1 - b * b) / (1 + math.sqrt(1 - (1 - v * v) * (1 - b * b)))  # b^2 + v^2 t^2 = (1 - t)^2
    tt = te * x
    r = np.sqrt(b * b + v * v * tt * tt)
    vr = v * v * tt / r
    return te * np.sum(w * (P(tt, r) * (1 - vr**2) + Q(tt, r) * (v * v - vr**2)))


def static(b, kind):  # string (per tension) or wall, at the distance b, in units 8 pi G mu L^4 and 8 pi G sigma L^5
    m = math.sqrt(1 - b * b)
    s_, ws = (x + 1) / 2 * m, w / 2 * m
    tot = 0.0
    for a, wa in zip(s_, ws):
        r = math.hypot(a, b)
        c = (a / r) ** 2
        tt = (1 - r) * x
        i1, i2 = (1 - r) * np.sum(w * P(tt, r)), (1 - r) * np.sum(w * Q(tt, r))
        tot += wa * (2 * (i1 * (1 + c) - i2 * (1 - c)) if kind == "string" else 2 * math.pi * a * (i1 * (1 + c) - i2 * (2 - c)))
    return tot


closed = lambda b: 2 * (1 / (6 * b) - 1 / 18 - b * b / 6 + b**3 / 18 + math.log(b) / 3)
assert abs(particle(0.4, 0.0) - closed(0.4)) < 1e-9
assert abs(static(0.3, "string") + 0.105) < 1e-3 and abs(static(0.3, "wall") + math.pi * 0.7**4 * 3.6 / 15) < 1e-3
fig, axs = plt.subplots(1, 2, figsize=(W, 1.95))
b = np.linspace(0.04, 0.9995, 160)
for v, ls, c in ((0.0, "-", "black"), (0.6, "--", "black"), (1.0, "-", "0.6")):
    axs[0].plot(b, [particle(q, v) for q in b], ls=ls, color=c, label=f"$v={v:g}$")
axs[0].plot([1, 1.4], [0, 0], color="black"); axs[0].set_yscale("symlog", linthresh=0.01, linscale=0.6); axs[0].set_ylim(-0.003, 12)
axs[0].set_xlim(0, 1.4); axs[0].legend(fontsize=6.5, loc="upper right", handlelength=1.8); axs[0].set_title("particle", fontsize=8.5, pad=3)
axs[1].plot(b, [static(q, "string") for q in b], color="black", label="string"); axs[1].plot(b, [static(q, "wall") for q in b], color="black", ls="--", label="wall")
axs[1].plot([1, 1.4], [0, 0], color="black"); axs[1].set_xlim(0, 1.4); axs[1].legend(fontsize=6.5, loc="lower right", handlelength=1.8)
axs[1].set_title("under tension", fontsize=8.5, pad=3); axs[1].yaxis.tick_right()
for a in axs:
    a.set_xticks([0, 0.5, 1], ["0", "0.5", "1"]); a.axhline(0, color="black", lw=0.4); a.axvline(1, color="0.6", lw=0.5, ls=":"); a.set_xlabel("$b/L$")
axs[0].set_ylabel(r"$\delta V$")
fig.subplots_adjust(wspace=0.12)
fig.savefig("fig_sources.pdf", bbox_inches="tight", pad_inches=0.02)
print("particles at b = 0.3, v = 0, 0.6, 1:", [round(particle(0.3, v), 4) for v in (0, 0.6, 1.0)])
