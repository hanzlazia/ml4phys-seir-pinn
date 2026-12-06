"""Draws the architecture of the INVERSE problem: only I(t) is observed, beta and gamma are learned.
Run:  python build/make_architecture_inverse.py   -> figs/results/model_architecture_inverse.png
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from wirep import core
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
    box(15.55, y - 0.24, 1.5, 0.48, c=RED if nm == "i" else NAVY, lw=2.6 if nm == "i" else 1.6)
    txt(16.3, y, r"$%s(\tau)$" % nm, c=RED if nm == "i" else "black")

# ============ data panel: what the network is given ============
x0, y0, w, h = 10.4, 7.25, 7.9, 2.75
box(x0, y0, w, h, RED, ls="--", lw=1.6)
dis = core.DISEASES["COVID-19"]
t_obs = np.arange(2.0, dis["T"] + 1e-9, 2.0)
I_true = core.solve(dis, np.concatenate([[0.0], t_obs]))[1:, 2] / dis["N"]
I_obs = np.clip(I_true * (1 + np.random.default_rng(20_000 + 7).normal(0, 0.05, I_true.shape)), 0, None)
tt = np.linspace(0, dis["T"], 600)
U = core.solve(dis, tt) / dis["N"]
ia = ax.inset_axes([x0 + 0.75, y0 + 0.55, 3.35, 1.55], transform=ax.transData)
ia.plot(tt, U[:, 0], color=GRAY, lw=1.4, ls="--")
ia.plot(tt, U[:, 3], color=GRAY, lw=1.4, ls="--")
ia.scatter(t_obs, I_obs, s=5, color=RED, zorder=3)
for s_ in ("top", "right"):
    ia.spines[s_].set_visible(False)
ia.set_xlim(0, 300); ia.set_ylim(0, 1.02); ia.set_xticks([0, 100, 200, 300]); ia.set_yticks([0, 0.5, 1])
ia.tick_params(labelsize=10); ia.set_xlabel("day", fontsize=11, labelpad=0)
txt(x0 + w / 2, y0 + h - 0.28, "Data: only $I(t)$ is observed", 15, RED)
txt(x0 + 4.65, y0 + 1.95, "red dots: $I_j$, one every", 12, ha="left")
txt(x0 + 4.65, y0 + 1.62, "2 days, 5 % noise (150 pts)", 12, ha="left")
txt(x0 + 4.65, y0 + 1.2, "grey dashed: $S$, $R$ (never", 12, ha="left")
txt(x0 + 4.65, y0 + 0.87, "given, must be found)", 12, ha="left")
txt(x0 + 4.65, y0 + 0.45, r"$\beta,\gamma$ unknown, $\sigma$ known", 12, ha="left")

# ============ loss part (red) ============
YL = 1.0
line([16.3, 16.3], [6.65 - 3 * 0.52 - 0.24, 2.45], RED)
line([16.3, 6.9], [2.45, 2.45], RED)
arrow((6.9, 2.45), (6.9, YL + 0.5), RED)
arrow((11.0, 2.45), (11.0, YL + 0.5), RED)
txt(11.25, 2.15, "autograd at 2,000 points", 13, ha="left"); txt(11.25, 1.85, "(all four: s, e, i, r)", 13, ha="left")
txt(1.9, YL + 0.2, r"observed $I_j$ (red dots)"); txt(1.9, YL - 0.2, r"every 2 days, at $\tau_j$")
arrow((3.5, YL), (5.6, YL), RED)
box(5.6, YL - 0.5, 2.6, 1.0, RED); txt(6.9, YL + 0.2, r"Data loss $\mathcal{L}_{data}$", 16)
txt(6.9, YL - 0.22, r"only $i(\tau_j)$ vs $I_j$", 13)
box(10.2, YL - 0.5, 1.6, 1.0, RED); txt(11.0, YL, r"$du/d\tau$", 17)
arrow((11.8, YL), (12.5, YL), RED)
box(12.5, YL - 0.62, 3.5, 1.24, RED); txt(14.25, YL + 0.36, "Residual")
txt(14.25, YL - 0.12, r"$r=\dfrac{1}{T}\dfrac{du}{d\tau}-f(u;\hat\beta,\sigma,\hat\gamma)$", 14)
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
txt(4.6, -1.55, r"Trainable: $\hat\beta=e^{\vartheta_1}$, $\hat\gamma=e^{\vartheta_2}$, start $\hat\beta=0.2$, $\hat\gamma=0.1$", 13.5)
txt(4.6, -1.92, r"updated together with the network weights; $\sigma$ fixed", 13.5)
line([8.9, 14.8], [-1.72, -1.72], RED, 1.5, "--")
line([14.8, 14.8], [-1.72, -0.9], RED, 1.5, "--")
arrow((14.8, -0.9), (14.8, YL - 0.62), RED, 1.5, "--")

txt(16.7, -1.45, "after training:", 13, RED)
txt(16.7, -1.8, r"read $\hat\beta$, $\hat\gamma$; hidden", 13, RED)
txt(16.7, -2.15, r"$s, e, r$ from the network", 13, RED)
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figs", "results", "model_architecture_inverse.png"), dpi=170, facecolor="white")
print("saved")
