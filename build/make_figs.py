"""Explanatory figures of the talk (SEIR flow, observed vs hidden, why a PINN, QR code).
    python build/make_figs.py [repo URL for the QR code]     -> figs/*.png
The result figures are made by build/result_figs.py."""
import os, sys, glob, json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
FIG = os.path.join(ROOT, "figs")
REPO = ROOT
RES = os.path.join(REPO, "results")
sys.path.insert(0, REPO)
from wirep import core  # noqa: E402
os.makedirs(FIG, exist_ok=True)

# ── palette ───────────────────────────────────────────────────────────
NAVY, TEAL, CORAL, AMBER, SKY, PURPLE, INK, MUTED, CARD = (
    "#12263A", "#1E5AA8", "#E4572E", "#F3A712", "#4C9BE8", "#7B61FF", "#1F2A33", "#7A8691", "#F3F6F9")
COMP = {"S": SKY, "E": AMBER, "I": CORAL, "R": "#5E6B78"}
ACOL = {"WIRE-P": TEAL, "WIRE-P-A": "#7FA6D6", "WIRE-P(phi=0)": "#B4CBE8", "MV-Morlet": AMBER,
        "Tanh": CORAL, "Sigmoid": PURPLE, "ReLU": "#9AA5AE", "SIREN": SKY, "Fourier": "#2F5D8A"}
DIS = ["Hantavirus", "SARS-2003", "COVID-19"]

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "mathtext.fontset": "cm", "font.size": 12,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
    "axes.edgecolor": "#5B6770", "axes.labelcolor": INK, "xtick.color": "#5B6770", "ytick.color": "#5B6770",
    "legend.frameon": False, "savefig.dpi": 250, "axes.facecolor": "none", "figure.facecolor": "none",
})



def save(fig, name, transparent=True):
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight", transparent=transparent,
                facecolor="none" if transparent else "white", pad_inches=0.04)
    plt.close(fig)
    print("wrote", name)


def bare(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def ref(dis, n=1000):
    t = np.linspace(0, dis["T"], n)
    return t, core.solve(dis, t) / dis["N"]


def inverse_obs(dis, seed=1, noise=0.10):
    t_obs = np.arange(2.0, dis["T"] + 1e-9, 2.0)
    I_true = core.solve(dis, np.concatenate([[0.0], t_obs]))[1:, 2] / dis["N"]
    nrng = np.random.default_rng(20_000 + seed)
    return t_obs, np.clip(I_true * (1.0 + nrng.normal(0.0, noise, I_true.shape)), 0, None)


def run(exp, d, act, seed, noise=None):
    tag = f"{exp}_{d}_{act}_s{seed}" + (f"_n{noise}" if noise else "")
    f = os.path.join(RES, exp, tag)
    return json.load(open(f + ".json")), np.load(f + ".npz")


def frac(pr, N):
    return pr / N if pr.max() > 1.5 else pr


def fig_seir_flow():
    fig, ax = plt.subplots(figsize=(7.2, 1.9)); bare(ax)
    ax.set_xlim(0, 9); ax.set_ylim(0, 2.0)
    labs = ["Susceptible", "Exposed", "Infectious", "Recovered"]
    xs = [0.9, 3.3, 5.7, 8.1]
    for (nm, c), lab, x in zip(COMP.items(), labs, xs):
        ax.add_patch(Circle((x, 1.2), 0.52, fc=c, ec="none"))
        ax.text(x, 1.2, nm, ha="center", va="center", fontsize=24, weight="bold", color="white")
        ax.text(x, 0.35, lab, ha="center", fontsize=13, color=INK)
    for i, rr in enumerate(["$\\beta SI$", "$\\sigma E$", "$\\gamma I$"]):
        ax.add_patch(FancyArrowPatch((xs[i] + 0.58, 1.2), (xs[i + 1] - 0.58, 1.2), arrowstyle="-|>",
                                     mutation_scale=16, color=INK, lw=1.5))
        ax.text((xs[i] + xs[i + 1]) / 2, 1.42, rr, ha="center", fontsize=17)
    save(fig, "seir_flow.png")


def fig_observed_hidden():
    dis = core.DISEASES["COVID-19"]
    t, u = ref(dis)
    t_obs, y = inverse_obs(dis)
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    for k, nm in enumerate("SER"):
        idx = "SEIR".index(nm)
        ax.plot(t, u[:, idx] * 100, color=COMP[nm], lw=1.8, ls="--", alpha=0.75, label=f"{nm}  hidden")
    ax.scatter(t_obs, y * 100, s=8, color=CORAL, zorder=3, label="I  observed (10 % noise)")
    ax.set_xlabel("time (days)"); ax.set_ylabel("% of population"); ax.set_xlim(0, 300)
    ax.legend(fontsize=9.5, loc="center right")
    save(fig, "observed_hidden.png")


def fig_why_pinn():
    from scipy.optimize import least_squares
    dis = core.DISEASES["COVID-19"]
    t, u = ref(dis)
    t_obs, y = inverse_obs(dis)
    # (a) classical least squares on beta, gamma
    def sim(th):
        d = dict(dis, beta=np.exp(th[0]), gamma=np.exp(th[1]))
        return core.solve(d, np.concatenate([[0.0], t_obs]), 1e-8, 1e-8)[1:, 2] / dis["N"]
    best = min((least_squares(lambda th: sim(th) - y, np.log([b, g])) for b, g in [(0.2, 0.1), (0.5, 0.05), (0.3, 0.2)]),
               key=lambda r: r.cost)
    bL, gL = np.exp(best.x)
    uL = core.solve(dict(dis, beta=bL, gamma=gL), t) / dis["N"]
    # (b) plain MLP on the same noisy points (data only)
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(1, 64), torch.nn.Tanh(), torch.nn.Linear(64, 64), torch.nn.Tanh(),
                              torch.nn.Linear(64, 64), torch.nn.Tanh(), torch.nn.Linear(64, 1))
    X = torch.tensor(t_obs[:, None] / dis["T"]); Y = torch.tensor(y[:, None] / y.max())
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for _ in range(6000):
        opt.zero_grad(); l = ((net(X) - Y) ** 2).mean(); l.backward(); opt.step()
    te = np.linspace(0, 400, 800)
    with torch.no_grad():
        yn = net(torch.tensor(te[:, None] / dis["T"])).numpy().ravel() * y.max()
    # (c) PINN (WIRE-P, inverse benchmark run with the same data)
    r, z = run("E4_inverse", "COVID-19", "WIRE-P", 1, 0.1)
    pr = frac(z["pred"], dis["N"])
    panels = [("ls", lambda ax: (ax.plot(t, uL[:, 2] * 100, color=NAVY, lw=2),
                                 ax.text(0.97, 0.93, f"$\\hat\\beta$={bL:.3f}  $\\hat\\gamma$={gL:.3f}", transform=ax.transAxes, ha="right", va="top", fontsize=11))),
              ("nn", lambda ax: (ax.plot(te, yn * 100, color=PURPLE, lw=2), ax.axvspan(300, 400, color="#EEE", zorder=0),
                                 ax.text(350, 20, "beyond\ndata", ha="center", fontsize=10, color=MUTED),
                                 ax.text(0.36, 0.93, "no $\\beta,\\gamma$;  no S, E, R", transform=ax.transAxes, va="top", fontsize=11))),
              ("pinn", lambda ax: ([ax.plot(z["t"], pr[:, k] * 100, color=c, lw=1.8) for k, c in enumerate(COMP.values())],
                                   ax.text(0.97, 0.93, f"$\\hat\\beta$={r['rates']['beta']:.3f}  $\\hat\\gamma$={r['rates']['gamma']:.3f}",
                                           transform=ax.transAxes, ha="right", va="top", fontsize=11)))]
    for name, draw in panels:
        fig, ax = plt.subplots(figsize=(3.7, 2.45))
        draw(ax)
        ax.scatter(t_obs[::2], y[::2] * 100, s=7, color=CORAL, zorder=4)
        ax.set_xlim(0, 400 if name == "nn" else 300); ax.set_ylim(-3 if name == "nn" else 0, 105 if name == "pinn" else 40)
        ax.set_xlabel("time (days)", fontsize=10); ax.tick_params(labelsize=9)
        save(fig, f"why_{name}.png")
    print("LS fit", bL, gL)


def fig_qr(url):
    try:
        import qrcode
    except ImportError:
        print("qrcode not installed; skip"); return
    img = qrcode.make(url, border=1)
    img.save(os.path.join(FIG, "qr.png")); print("wrote qr.png")

if __name__ == "__main__":
    fig_seir_flow(); fig_observed_hidden()
    if os.path.isdir(os.path.join(RES, "E4_inverse")):
        fig_why_pinn()
    else:
        print("raw per-run files not found (results/E4_inverse): why_*.png skipped, see README")
    fig_qr(sys.argv[1] if len(sys.argv) > 1 else "https://github.com/hanzlazia/ml4phys-seir-pinn")
