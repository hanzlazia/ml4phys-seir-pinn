"""Every result figure shown in the slides, made from this repository's results.

  python build/result_figs.py      -> figs/results/*.png

Needs results/all_results.csv and, for the curve figures, the raw per-run files
(results/E1_main ... results/E5_real, see README)."""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from wirep import core
from wirep.data import REAL_DATASETS

ROOT = os.path.join(HERE, "..", "results")
FIG = os.path.join(HERE, "..", "figs", "results")
os.makedirs(FIG, exist_ok=True)
DIS = ["Hantavirus", "SARS-2003", "COVID-19"]
SEEDS = [42, 7, 123, 2024, 314, 1, 2, 3, 4, 5]
BLUE, GREY, RED = "#1a6eb5", "#8a8a8a", "#b2182b"
COL = {"WIRE-P": "#1a6eb5", "MV-Morlet": "#e07b00", "Tanh": "#7f7f7f", "Sigmoid": "#b2182b",
       "SIREN": "#6a3d9a", "Fourier": "#33a02c", "ReLU": "#a6761d"}
plt.rcParams.update({"font.family": "serif", "font.size": 9, "savefig.dpi": 300, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False})
# style of the activation and real-data figures
STYLE_B = {"font.size": 10, "grid.alpha": 0.3, "axes.spines.top": True, "axes.spines.right": True,
           "legend.frameon": True}
rng = np.random.default_rng(0)
df = pd.read_csv(os.path.join(ROOT, "all_results.csv"))
fw = df[df.exp == "E1_main"]


def boot_ratio(a, b, n=10000):
    d = np.log(a) - np.log(b)
    idx = rng.integers(0, len(d), (n, len(d)))
    m = d[idx].mean(1)
    return np.exp(d.mean()), np.exp(np.percentile(m, 2.5)), np.exp(np.percentile(m, 97.5))


def fig_forest():
    others = ["WIRE-P-A", "WIRE-P(phi=0)", "MV-Morlet", "MV-Morlet-A", "MV-Morlet+", "Tanh", "ReLU", "Sigmoid", "SIREN", "Fourier"]
    labels = ["WIRE-P-A", "WIRE-P ($\\phi{=}0$)", "MV-Morlet", "MV-Morlet-A", "MV-Morlet+", "Tanh", "ReLU", "Sigmoid", "SIREN", "Fourier"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    rows = []
    for ax, d in zip(axes, DIS):
        s = fw[fw.disease == d]
        a = s[s.act == "WIRE-P"].set_index("seed").mean_rel
        for k, o in enumerate(others):
            b = s[s.act == o].set_index("seed").mean_rel
            c = a.index.intersection(b.index)
            r, lo, hi = boot_ratio(a.loc[c].values, b.loc[c].values)
            col = BLUE if hi < 1 else (RED if lo > 1 else GREY)
            ax.plot([lo, hi], [k, k], color=col, lw=2)
            ax.plot(r, k, "o", color=col, ms=5)
            rows.append((d, o, r, lo, hi))
        ax.axvline(1, color="k", lw=0.8)
        ax.set_xscale("log")
        ax.set_xlim(0.05, 3)
        ax.set_title(d)
        ax.set_xlabel("Error ratio WIRE-P / other (below 1 favours WIRE-P)")
        ax.set_yticks(range(len(others)))
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
    for ax, l in zip(axes, "abc"):
        ax.text(-0.02, 1.04, f"({l})", transform=ax.transAxes, fontsize=10, fontweight="bold", ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_forest_ratio.png"), dpi=300)
    plt.close(fig)
    return pd.DataFrame(rows, columns=["disease", "other", "ratio", "lo", "hi"])


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def fig_failure():
    inv = df[df.exp == "E4_inverse"].copy()
    inv["fail"] = inv.beta_err > 50
    acts = ["WIRE-P", "WIRE-P-A", "MV-Morlet", "Tanh", "Sigmoid"]
    noises = sorted(inv.noise.unique())
    cols = ["#1a6eb5", "#e07b00", "#b2182b"]
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    w = 0.26
    out = []
    for k, nz in enumerate(noises):
        for i, a in enumerate(acts):
            s = inv[(inv.act == a) & (inv.noise == nz)]
            f, n = int(s.fail.sum()), len(s)
            lo, hi = wilson(f, n)
            x = i + (k - 1) * w
            ax.bar(x, 100 * f / n, w * 0.9, color=cols[k], label=f"{int(round(nz * 100))}% noise" if i == 0 else None)
            ax.plot([x, x], [100 * lo, 100 * hi], color="k", lw=0.9)
            out.append((a, nz, f, n))
    ax.set_xticks(range(len(acts)))
    ax.set_xticklabels(acts)
    ax.set_ylabel("Failed runs (%)")
    ax.set_ylim(0, 105)
    ax.legend(ncol=3, loc="upper left", fontsize=8)
    ax.set_title("Inverse problem, 30 runs per bar (3 diseases $\\times$ 10 seeds); bars show 95% Wilson intervals", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_failure_rate.png"), dpi=300)
    plt.close(fig)
    return out


def fig_physics_weight():
    """E4 (physics weight 1) against E6 (physics weight 100): failed runs out of 90 per activation."""
    if "E6_inverse_w100" not in set(df.exp):
        return
    acts = ["WIRE-P", "Tanh", "Sigmoid"]
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    w = 0.36
    for k, (exp, lab, c) in enumerate((("E4_inverse", "physics weight 1 (default)", "#8a8a8a"),
                                       ("E6_inverse_w100", "physics weight 100", "#1a6eb5"))):
        for i, a in enumerate(acts):
            s = df[(df.exp == exp) & (df.act == a)]
            f, n = int((s.beta_err > 50).sum()), len(s)
            lo, hi = wilson(f, n)
            x = i + (k - 0.5) * w
            ax.bar(x, 100 * f / n, w * 0.9, color=c, label=lab if i == 0 else None)
            ax.plot([x, x], [100 * lo, 100 * hi], color="k", lw=0.9)
            ax.text(x, 100 * hi + 2, f"{f}/{n}", ha="center", fontsize=8)
    ax.set_xticks(range(len(acts)))
    ax.set_xticklabels(acts)
    ax.set_ylabel("Failed runs (%)")
    ax.set_ylim(0, 105)
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("Inverse problem, 90 runs per bar (3 diseases $\\times$ 3 noise levels $\\times$ 10 seeds); 95% Wilson intervals",
                 fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_physics_weight.png"), dpi=300)
    plt.close(fig)


def fig_phase():
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.2), sharey=False)
    for ax, d in zip(axes, DIS):
        s = fw[fw.disease == d]
        a = s[s.act == "WIRE-P(phi=0)"].set_index("seed").mean_rel
        b = s[s.act == "WIRE-P"].set_index("seed").mean_rel
        c = a.index.intersection(b.index)
        for sd in c:
            ax.plot([0, 1], [a[sd], b[sd]], color=BLUE if b[sd] < a[sd] else RED, lw=1, alpha=0.8, marker="o", ms=3)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["without\nphase", "with\nphase"])
        ax.set_yscale("log")
        ax.set_title(f"{d}: lower in {int((b.loc[c] < a.loc[c]).sum())} of {len(c)}", fontsize=9)
        ax.set_xlim(-0.3, 1.3)
    axes[0].set_ylabel("Mean relative $L_2$ error")
    for ax, l in zip(axes, "abc"):
        ax.text(-0.02, 1.04, f"({l})", transform=ax.transAxes, fontsize=10, fontweight="bold", ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_phase_pairs.png"), dpi=300)
    plt.close(fig)


def npz(exp, d, a, s, tag=""):
    p = os.path.join(ROOT, exp, f"{exp}_{d}_{a}_s{s}{tag}.npz")
    return np.load(p) if os.path.exists(p) else None


def fig_inverse_fit(d="COVID-19", noise_tag="_n0.05"):
    dis = core.DISEASES[d]
    # first seed on which tanh collapsed but WIRE-P did not
    seed = None
    for s in SEEDS:
        jt = os.path.join(ROOT, "E4_inverse", f"E4_inverse_{d}_Tanh_s{s}{noise_tag}.json")
        jw = os.path.join(ROOT, "E4_inverse", f"E4_inverse_{d}_WIRE-P_s{s}{noise_tag}.json")
        if os.path.exists(jt) and os.path.exists(jw):
            if json.load(open(jt, encoding="utf-8"))["beta_err"] > 50 and json.load(open(jw, encoding="utf-8"))["beta_err"] < 50:
                seed = s
                break
    if seed is None:
        return
    t = npz("E4_inverse", d, "WIRE-P", seed, noise_tag)["t"]
    ref = core.solve(dis, t) / dis["N"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    names = ["Susceptible $s(t)$", "Infectious $i(t)$ (observed)", "Recovered $r(t)$"]
    idx = [0, 2, 3]
    info = {}
    for a in ["WIRE-P", "Tanh"]:
        z = npz("E4_inverse", d, a, seed, noise_tag)
        r = json.load(open(os.path.join(ROOT, "E4_inverse", f"E4_inverse_{d}_{a}_s{seed}{noise_tag}.json")))
        info[a] = (z["pred"] / dis["N"], r)
    for ax, k, nm in zip(axes, idx, names):
        ax.plot(t, ref[:, k], color="k", lw=2.4, label="Reference")
        ax.plot(t, info["WIRE-P"][0][:, k], color=COL["WIRE-P"], lw=1.5, ls="--",
                label=f"WIRE-P ($\\hat\\beta$ error {info['WIRE-P'][1]['beta_err']:.1f}%)")
        ax.plot(t, info["Tanh"][0][:, k], color=COL["Tanh"], lw=1.5, ls=":",
                label=f"Tanh, collapsed ($\\hat\\beta$ error {info['Tanh'][1]['beta_err']:.0f}%)")
        ax.set_title(nm)
        ax.set_xlabel("Day")
    axes[0].set_ylabel("Fraction of population")
    axes[1].legend(fontsize=7.5, loc="upper right")
    for ax, l in zip(axes, "abc"):
        ax.text(-0.02, 1.04, f"({l})", transform=ax.transAxes, fontsize=10, fontweight="bold", ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_inverse_reconstruction.png"), dpi=300)
    plt.close(fig)
    print("inverse reconstruction seed", seed)


def fig_schedule():
    e1, e2 = 4000, 4000
    ep = np.arange(e1 + e2)
    lr = np.empty(e1 + e2)
    q = e1 // 4
    for i in range(e1):
        lr[i] = 1e-6 + (2e-4 - 1e-6) * i / q if i < q else 8e-6 + (2e-4 - 8e-6) * 0.5 * (1 + np.cos(np.pi * (i - q) / (e1 - q)))
    for i in range(e2):
        lr[e1 + i] = 3e-7 + (8e-6 - 3e-7) * 0.5 * (1 + np.cos(np.pi * i / e2))
    lam = np.concatenate([np.full(e1, 10.0), 10.0 * (1.0 / 10.0) ** (np.arange(e2) / (e2 - 1))])
    fig, ax = plt.subplots(1, 1, figsize=(6.6, 3.0))
    ax.semilogy(ep, lr, color="#1a6eb5", lw=1.8, label="Adam learning rate")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning rate", color="#1a6eb5")
    ax2 = ax.twinx()
    ax2.plot(ep, lam, color="#b2182b", lw=1.8, label="Data weight $\\lambda$")
    ax2.set_ylabel("Data weight $\\lambda$", color="#b2182b")
    ax2.set_ylim(0, 17)
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    ax.axvline(e1, color="k", lw=0.8, ls="--")
    ax.axvspan(e1 + e2, e1 + e2 + 1500, color="#dddddd", alpha=0.6)
    ax.set_xlim(0, e1 + e2 + 1500)
    for x, s in ((e1 / 2, "Phase 1\nAdam, EMA"), (e1 + e2 / 2, "Phase 2\nAdam, $\\lambda$ decays"),
                 (e1 + e2 + 750, "Phase 3\nL-BFGS,\n$\\lambda=1$")):
        ax.text(x, 4.5e-4, s, ha="center", va="bottom", fontsize=8)
    ax.set_ylim(1e-7, 4e-3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_schedule.png"), dpi=300)
    plt.close(fig)


def fig_activation():
    """Activation shapes and their integrals (admissibility)."""
    import torch
    z = np.linspace(-8, 8, 2001)
    w, a, p = 1.25, 4.0, 4.0
    phi = np.arctan(a * w)
    env = (1 + a * z * z) ** (-p)
    kappa = core.rational_cos_ratio(torch.tensor([w]), torch.tensor([a]), torch.tensor([p])).item()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    axes[0].plot(z, np.cos(w * z) * np.exp(-z * z / 2), color="#e07b00", label="MV-Morlet")
    axes[0].plot(z, (np.cos(w * z) - np.exp(-w * w / 2)) * np.exp(-z * z / 2), color="#e07b00", ls=":",
                 label="MV-Morlet-A (zero mean)")
    axes[0].plot(z, np.cos(w * z + phi) * env, color="#1a6eb5", label="WIRE-P")
    axes[0].plot(z, (np.cos(w * z + phi) - np.cos(phi) * kappa) * env, color="#2ca02c", ls="--",
                 label="WIRE-P-A (zero mean)")
    axes[0].set_xlim(-4, 4)
    axes[0].set_title(f"(a) shapes, $\\omega$={w}, $\\alpha$={a}, $p$={p}")
    axes[0].legend(fontsize=7)
    ws = np.linspace(0.5, 2.0, 61)
    from scipy.integrate import quad
    for aa, pp, ls in ((4.0, 4.0, "-"), (1.0, 2.0, "--"), (0.25, 1.5, ":")):
        vals = []
        for ww in ws:
            ph = np.arctan(aa * ww)
            k = core.rational_cos_ratio(torch.tensor([ww]), torch.tensor([aa]), torch.tensor([pp])).item()
            E = np.sqrt(np.pi / aa) * np.exp(__import__("math").lgamma(pp - 0.5) - __import__("math").lgamma(pp))
            vals.append(np.cos(ph) * k * E)
        axes[1].plot(ws, vals, color="#1a6eb5", ls=ls, label=f"WIRE-P, $\\alpha$={aa}, $p$={pp}")
    axes[1].plot(ws, np.sqrt(2 * np.pi) * np.exp(-ws ** 2 / 2), color="#e07b00", label="MV-Morlet")
    axes[1].axhline(0, color="#2ca02c", ls="--", label="WIRE-P-A / MV-Morlet-A")
    axes[1].set_xlabel("$\\omega$")
    axes[1].set_title("(b) $\\int\\psi(z)\\,dz$ (zero = admissible)")
    axes[1].legend(fontsize=7)
    axes[2].semilogy(z[z > 0], env[z > 0], color="#1a6eb5", label="rational $(1+\\alpha z^2)^{-p}$")
    axes[2].semilogy(z[z > 0], np.exp(-z[z > 0] ** 2 / 2), color="#e07b00", label="Gaussian $e^{-z^2/2}$")
    axes[2].set_ylim(1e-12, 2)
    axes[2].set_title("(c) envelope tails")
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_activation_admissibility.png"))
    plt.close(fig)


def fig_real():
    """1978 boarding-school data and the PINN forecasts (median and range over 10 seeds)."""
    name = "BoardingSchool-1978"
    ds = REAL_DATASETS[name]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    cols = {"WIRE-P": "#1a6eb5", "WIRE-P-A": "#2ca02c", "MV-Morlet": "#e07b00", "Tanh": "#7f7f7f"}
    styles = {"WIRE-P": "-", "WIRE-P-A": "--", "MV-Morlet": "-.", "Tanh": ":"}
    for a, c in cols.items():
        files = sorted(glob.glob(os.path.join(ROOT, "E5_real", f"E5_real_{name}_{a.replace('(', '').replace(')', '').replace('=', '')}_s*.npz")))
        if not files:
            continue
        P = np.array([np.load(f)["pred"][:, 2] for f in files])
        tt = np.load(files[0])["t"]
        ax.plot(tt, np.median(P, 0), color=c, lw=1.8, ls=styles[a], label=f"{a} (median, n={len(files)})")
        ax.fill_between(tt, P.min(0), P.max(0), color=c, alpha=0.15)
    t = np.asarray(ds["t"])
    y = np.asarray(ds["I"])
    tr = t <= ds["train_days"]
    ax.scatter(t[tr], y[tr], color="k", zorder=5, s=18, label="Observed (training)")
    ax.scatter(t[~tr], y[~tr], facecolor="white", edgecolor="k", zorder=5, s=22, label="Observed (held out)")
    ax.axvline(ds["train_days"] + 0.5, color="red", ls="--", lw=1)
    ax.set_xlabel("Day")
    ax.set_ylabel("Pupils confined to bed, $I(t)$")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_real_boarding_school.png"))
    plt.close(fig)


def fig_forward_wirep(seed=42):
    """Forward problem: WIRE-P prediction of i(t) against the ODE solution, one seed per disease."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.0))
    for ax, d, l in zip(axes, DIS, "abc"):
        dis = core.DISEASES[d]
        z = npz("E1_main", d, "WIRE-P", seed)
        t = z["t"]
        ref = core.solve(dis, t)[:, 2] / dis["N"]
        ax.plot(t, 100 * ref, color="k", lw=3, label="Reference (ODE solver)")
        ax.plot(t, 100 * z["pred"][:, 2] / dis["N"], color=BLUE, lw=1.6, ls="--", label=f"WIRE-P (seed {seed})")
        ax.set_title(d, fontsize=11)
        ax.set_xlabel("Day")
        ax.text(-0.02, 1.04, f"({l})", transform=ax.transAxes, fontsize=10, fontweight="bold", ha="right")
    axes[0].set_ylabel("Infectious fraction $i(t)$ (%)")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_forward_wirep.png"))
    plt.close(fig)


def _loss_curve(exp, d, a, s):
    """Total loss of one run against the training step. The stored history keeps every
    k-th step, k = len(history) // 2000, where history = 8000 Adam steps + L-BFGS evaluations."""
    z = npz(exp, d, a, s)
    r = df[(df.exp == exp) & (df.disease == d) & (df.act == a) & (df.seed == s)]
    if z is None or r.empty:
        return None
    n_full = int(core.BUDGET["n_p1"] + core.BUDGET["n_p2"] + r.lbfgs.iloc[0])
    k = max(1, n_full // 2000)
    h = z["hist_total"]
    return np.arange(len(h)) * k, h


def fig_loss(exp="E1_main", acts=("MV-Morlet", "WIRE-P")):
    """Training loss of WIRE-P and MV-Morlet: mean over 10 seeds with +-1 standard deviation."""
    n1, n2 = core.BUDGET["n_p1"], core.BUDGET["n_p2"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, d in zip(axes, DIS):
        xmax = 0
        for a in acts:
            C = [c for c in (_loss_curve(exp, d, a, s) for s in SEEDS) if c is not None]
            end = min(c[0][-1] for c in C)
            grid = np.arange(0, end + 1, 4)
            L = np.log10(np.array([np.interp(grid, x, h) for x, h in C]))
            m, sd = L.mean(0), L.std(0)
            ax.fill_between(grid, 10 ** (m - sd), 10 ** (m + sd), color=COL[a], alpha=0.2,
                            label=f"{a}  $\\pm1\\sigma$ over {len(C)} seeds")
            ax.plot(grid, 10 ** m, color=COL[a], lw=2.2, label=f"{a}  mean over {len(C)} seeds")
            xmax = max(xmax, end)
        ax.axvline(n1, color="grey", ls="--", lw=1.2, label="Adam phase-2 start")
        ax.axvline(n1 + n2, color="red", ls="--", lw=1.2, label="L-BFGS start")
        ax.axvspan(n1 + n2, xmax, color="red", alpha=0.07)
        ax.set_yscale("log")
        ax.set_title(d, fontsize=13, fontweight="bold")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Loss (log scale)")
        ax.legend(fontsize=7.5, loc="lower left", frameon=True, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_loss_wirep_morlet.png"))
    plt.close(fig)


if __name__ == "__main__":
    fig_failure(); fig_forest(); fig_phase(); fig_schedule(); fig_physics_weight()
    with plt.rc_context(STYLE_B):
        fig_activation()
    if os.path.isdir(os.path.join(ROOT, "E1_main")):
        fig_forward_wirep(); fig_loss(); fig_inverse_fit()
        with plt.rc_context(STYLE_B):
            fig_real()
    else:
        print("raw per-run files not found: only the summary figures were made (see README)")
    print("figures written to", os.path.abspath(FIG))
