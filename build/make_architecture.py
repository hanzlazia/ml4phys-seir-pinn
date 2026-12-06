"""Draws the SEIR-PINN / WIRE-P architecture figure.
Run:  python build/make_architecture.py   -> figs/results/model_architecture.png
"""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch

NAVY, RED, GRAY = "#1F3A93", "#B01E1E", "#B5B5B5"
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 15})
fig = plt.figure(figsize=(15.2, 10.4))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 18.5); ax.set_ylim(-2.4, 10.2); ax.axis("off")


def box(x, y, w, h, c=NAVY, ls="-", lw=1.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.14",
                                fc="white", ec=c, lw=lw, ls=ls, zorder=2))


def arrow(p, q, c=NAVY, lw=1.8, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=16, color=c, lw=lw, ls=ls,
                                 shrinkA=0, shrinkB=0, zorder=3))


def line(xs, ys, c=NAVY, lw=1.8, ls="-"):
    ax.plot(xs, ys, color=c, lw=lw, ls=ls, solid_capstyle="butt", zorder=3)


def txt(x, y, s, size=15, c="black", ha="center", va="center"):
    ax.text(x, y, s, fontsize=size, color=c, ha=ha, va=va, zorder=4)


# ============ forward path (blue) ============
YC = 5.7
ax.add_patch(Circle((0.6, YC), 0.17, fc="white", ec=NAVY, lw=1.8, zorder=3))
arrow((0.8, YC), (1.7, YC))
txt(0.65, 4.95, r"$\tau=t/T$"); txt(0.65, 4.55, r"$\tau\in[0,1]$")

xs_l = [2.2, 3.5, 4.8, 6.1]
ys_n = [7.0, 6.45, 5.9, 4.7, 4.15, 3.6]
for i, x in enumerate(xs_l):
    if i + 1 < len(xs_l):
        for y1 in ys_n:
            for y2 in ys_n:
                ax.plot([x + 0.14, xs_l[i + 1] - 0.14], [y1, y2], color=GRAY, lw=0.5, zorder=1)
    for y in ys_n: ax.add_patch(Circle((x, y), 0.14, fc="white", ec=NAVY, lw=1.6, zorder=3))
    for dy in (5.55, 5.3, 5.05): ax.add_patch(Circle((x, dy), 0.035, fc=NAVY, ec=NAVY, zorder=3))
xo = 7.4; yo = [6.65, 6.05, 5.45, 4.85]
for y in yo:
    for y1 in ys_n: ax.plot([xs_l[-1] + 0.14, xo - 0.14], [y1, y], color=GRAY, lw=0.5, zorder=1)
for k, y in enumerate(yo):
    ax.add_patch(Circle((xo, y), 0.14, fc="white", ec=NAVY, lw=1.6, zorder=3))
    txt(xo + 0.4, y, r"$u_%d$" % (k + 1))
line([2.1, 2.1, 6.2, 6.2], [3.3, 3.1, 3.1, 3.3], "black", 1.5)
txt(4.15, 2.75, r"$4\times64$ neurons, activation $\psi_W$")
arrow((xo + 0.75, YC), (8.55, YC))

box(8.6, 5.05, 2.3, 1.3); txt(9.75, 6.0, "Softmax", 17)
txt(9.75, 5.6, r"$(s,e,i,r)$,"); txt(9.75, 5.25, r"$s+e+i+r=1$")
arrow((10.9, YC), (11.5, YC))
box(11.5, 4.9, 3.5, 1.6); txt(13.25, 6.25, "Initial-condition gate", 16)
txt(13.25, 5.8, r"$u(\tau)=u_0+(1-e^{-\tau/\tau_{ic}})$", 14.5)
txt(13.25, 5.4, r"$(u_{\mathcal{N}}(\tau)-u_0),\ \tau_{ic}=0.05$", 14.5)
txt(13.25, 5.05, r"$u(0)=u_0$ exactly", 14.5)
arrow((15.0, YC), (15.55, YC))
for k, nm in enumerate("seir"):
    y = 6.65 - k * 0.52
    box(15.55, y - 0.24, 1.5, 0.48, lw=1.6); txt(16.3, y, r"$%s(\tau)$" % nm)

# ============ activation inset ============
x0, y0, w, h = 10.9, 7.25, 7.0, 2.7
box(x0, y0, w, h, ls="--", lw=1.6)
ia = ax.inset_axes([x0 + 0.9, y0 + 0.8, 3.9, 1.15], transform=ax.transData)
z = np.linspace(-2.2, 2.2, 1500); om, al, p = 1.25, 4.0, 4.0; ph = np.arctan(al * om)
env = (1 + al * z * z) ** (-p); psi = np.cos(om * z + ph) * env
ia.plot(z, psi, color=NAVY, lw=2); ia.plot(z, env, color=RED, lw=1.5, ls="--")
ia.axhline(0, color="k", lw=0.6); ia.set_xlim(-2.2, 2.2); ia.set_ylim(-0.12, 1.08)
for s_ in ("top", "right"): ia.spines[s_].set_visible(False)
ia.set_xticks([-2, 0, 2]); ia.set_yticks([0, 0.5, 1.0]); ia.tick_params(labelsize=10)
ia.set_xlabel(r"$z=(x-b)/s$", fontsize=11, labelpad=0)
txt(x0 + 3.5, y0 + h - 0.28, r"$\psi_W(x)=\cos(\omega z+\phi)\,(1+\alpha z^2)^{-p}$")
ax.plot([x0 + 5.1, x0 + 5.5], [y0 + 1.75, y0 + 1.75], color=NAVY, lw=2); txt(x0 + 5.6, y0 + 1.75, r"$\psi_W$", 13, ha="left")
ax.plot([x0 + 5.1, x0 + 5.5], [y0 + 1.3, y0 + 1.3], color=RED, lw=1.5, ls="--"); txt(x0 + 5.6, y0 + 1.3, r"$(1+\alpha z^2)^{-p}$", 13, ha="left")
txt(x0 + 3.5, y0 + 0.2, r"per neuron: $\omega,b,s,p,\alpha$;  shown for $\omega=1.25,\ \alpha=4,\ p=4,\ \phi=\arctan(\alpha\omega)$", 10.5)
ax.plot([xs_l[0], x0], [ys_n[0] + 0.14, y0], color=NAVY, lw=1.3, ls="--", zorder=1)

# ============ loss part (red) ============
YL = 1.0
line([16.3, 16.3], [6.65 - 3 * 0.52 - 0.24, 2.45], RED)
line([16.3, 6.9], [2.45, 2.45], RED)
arrow((6.9, 2.45), (6.9, YL + 0.5), RED)
arrow((11.0, 2.45), (11.0, YL + 0.5), RED)
txt(11.25, 2.15, "automatic", 13, ha="left"); txt(11.25, 1.85, "differentiation", 13, ha="left")
txt(1.9, YL + 0.2, r"observations $y_j$"); txt(1.9, YL - 0.2, r"at anchor times $\tau_j$")
arrow((3.5, YL), (5.6, YL), RED)
box(5.6, YL - 0.5, 2.6, 1.0, RED); txt(6.9, YL, r"Data loss $\mathcal{L}_{data}$", 16)
box(10.2, YL - 0.5, 1.6, 1.0, RED); txt(11.0, YL, r"$du/d\tau$", 17)
arrow((11.8, YL), (12.5, YL), RED)
box(12.5, YL - 0.62, 3.5, 1.24, RED); txt(14.25, YL + 0.36, "Residual")
txt(14.25, YL - 0.12, r"$r=\dfrac{1}{T}\dfrac{du}{d\tau}-f(u;\theta)$")
arrow((16.0, YL), (16.6, YL), RED)
box(16.6, YL - 0.5, 1.6, 1.0, RED); txt(17.4, YL, r"$\mathcal{L}_{phys}$", 17)

# sum node: L_data and L_phys only
PX, PY = 12.2, -0.6
ax.add_patch(Circle((PX, PY), 0.3, fc="white", ec=RED, lw=1.8, zorder=3)); txt(PX, PY, "+", 18, RED)
line([6.9, 6.9], [YL - 0.5, PY], RED); arrow((6.9, PY), (PX - 0.3, PY), RED)
line([17.4, 17.4], [YL - 0.5, PY], RED); arrow((17.4, PY), (PX + 0.3, PY), RED)
txt(PX, PY - 0.62, r"$\mathcal{L}=\mathcal{L}_{phys}+\lambda\,\mathcal{L}_{data}$", 17, RED)

# theta feeds the residual
box(0.3, -2.15, 8.6, 0.85, RED, ls="--", lw=1.5)
txt(4.6, -1.72, r"$\theta_\ell=\exp(\vartheta_\ell)$,  $\theta=(\beta,\sigma,\gamma)$: fixed (forward) or learned (inverse)", 13.5)
line([8.9, 14.8], [-1.72, -1.72], RED, 1.5, "--")
line([14.8, 14.8], [-1.72, -0.9], RED, 1.5, "--")
arrow((14.8, -0.9), (14.8, YL - 0.62), RED, 1.5, "--")

import os
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figs", "results", "model_architecture.png"), dpi=170, facecolor="white")
print("saved")
