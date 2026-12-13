"""Quick check of the numbers and figures in the slides.

    python reproduce.py numbers              # the result numbers on the slides, from results/all_results.csv (seconds)
    python reproduce.py figures              # every result figure, rebuilt from the saved runs (about 1 min)
    python reproduce.py train                # retrain the slide-9 example from scratch: WIRE-P and tanh,
                                             # COVID-19, seed 7, 5 % noise (about 70 min on a CPU: tanh 12 min, WIRE-P 58 min)
    python reproduce.py train --real         # also retrain WIRE-P on the 1978 boarding-school data (slide 15, about +50 min)
    python reproduce.py train --device cuda  # use a GPU

The full study is 1,520 runs (several days, see run_all.sh); it is not needed to check
the slides. `train` reruns single runs and compares them with the stored result of the same run.
A rerun follows the same training path but is not bit-identical: floating-point sums are done
in a different order on another machine, thread count or CPU/GPU, so small differences in the
last digits grow during 11,000 training steps. The qualitative outcome (success or collapse)
is what a single rerun can confirm; the rates in the slides are medians over 10 seeds.
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CSV = os.path.join(HERE, "results", "all_results.csv")


# ── numbers ───────────────────────────────────────────────────────────────
def lsq_real():
    """Classical least-squares fit of the SEIR model to days 1-10 of the 1978 data."""
    from scipy.integrate import odeint
    from scipy.optimize import least_squares
    from wirep.data import REAL_DATASETS
    ds = REAL_DATASETS["BoardingSchool-1978"]
    N = ds["N"]
    t, y = np.asarray(ds["t"], float), np.asarray(ds["I"], float)
    tr = t <= ds["train_days"]

    def sim(p, tt):
        b, s, g = np.exp(p)
        f = lambda u, _: [-b * u[0] * u[2] / N, b * u[0] * u[2] / N - s * u[1], s * u[1] - g * u[2], g * u[2]]
        return odeint(f, [N - 1, 0, 1, 0], np.concatenate([[0], tt]), rtol=1e-10, atol=1e-10)[1:, 2]

    best = None
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for b0 in (0.5, 1, 2, 5, 10):
            for s0 in (0.3, 1, 3, 10):
                r = least_squares(lambda p: sim(p, t[tr]) - y[tr], np.log([b0, s0, 0.5]))
                if best is None or r.cost < best.cost:
                    best = r
    b, s, g = np.exp(best.x)
    pr = sim(best.x, t)
    rm = lambda m: float(np.sqrt(np.mean((pr[m] - y[m]) ** 2)))
    return dict(beta=b, sigma=s, gamma=g, R0=b / g, rmse_fit=rm(tr), rmse_fcst=rm(~tr))


def lsq_slide4():
    """Slide 4: least squares for beta, gamma on the COVID-19 inverse data (10 % noise, seed 1), as build/make_figs.py."""
    from scipy.optimize import least_squares
    from wirep import core
    dis = core.DISEASES["COVID-19"]
    t_obs = np.arange(2.0, dis["T"] + 1e-9, 2.0)
    I_true = core.solve(dis, np.concatenate([[0.0], t_obs]))[1:, 2] / dis["N"]
    y = np.clip(I_true * (1.0 + np.random.default_rng(20_000 + 1).normal(0.0, 0.10, I_true.shape)), 0, None)

    def sim(th):
        d = dict(dis, beta=np.exp(th[0]), gamma=np.exp(th[1]))
        return core.solve(d, np.concatenate([[0.0], t_obs]), 1e-8, 1e-8)[1:, 2] / dis["N"]
    best = min((least_squares(lambda th: sim(th) - y, np.log([b, g])) for b, g in [(0.2, 0.1), (0.5, 0.05), (0.3, 0.2)]),
               key=lambda r: r.cost)
    return np.exp(best.x)


def seed_fails(df, act):
    """Seed-groups (disease x seed, 30 per activation) with a failed run at any noise level.
    Failures repeat across the 3 noise levels of the same seed, so the 90 runs are not 90 independent units."""
    s = df[df.act == act].assign(fail=lambda x: x.beta_err > 50).groupby(["disease", "seed"]).fail.any()
    return int(s.sum()), len(s)


def lsq_real_profile(sigmas=(0.63, 1, 2, 5, 20, 100, 1000)):
    """Least squares on days 1-10 of the 1978 data with sigma FIXED: shows how weakly the data pin down R0."""
    from scipy.integrate import odeint
    from scipy.optimize import least_squares
    from wirep.data import REAL_DATASETS
    import warnings
    ds = REAL_DATASETS["BoardingSchool-1978"]
    N = ds["N"]
    t, y = np.asarray(ds["t"], float), np.asarray(ds["I"], float)
    tr = t <= ds["train_days"]

    def sim(b, s, g, tt):
        f = lambda u, _: [-b * u[0] * u[2] / N, b * u[0] * u[2] / N - s * u[1], s * u[1] - g * u[2], g * u[2]]
        return odeint(f, [N - 1, 0, 1, 0], np.concatenate([[0], tt]), rtol=1e-10, atol=1e-10)[1:, 2]
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in sigmas:
            best = min((least_squares(lambda q: sim(np.exp(q[0]), s, np.exp(q[1]), t[tr]) - y[tr], np.log([b0, g0]))
                        for b0 in (0.5, 1, 2, 5, 10) for g0 in (0.1, 0.3, 0.5, 1)), key=lambda r: r.cost)
            b, g = np.exp(best.x)
            pr = sim(b, s, g, t)
            out.append((s, b / g, float(np.sqrt(np.mean((pr[tr] - y[tr]) ** 2)))))
    return out


def numbers():
    from scipy.stats import fisher_exact
    d = pd.read_csv(CSV)
    e1, inv, real = d[d.exp == "E1_main"], d[d.exp == "E4_inverse"], d[d.exp == "E5_real"]
    print(f"runs: {len(d)}  " + ", ".join(f"{k} {v}" for k, v in d.exp.value_counts().sort_index().items()))
    rid = d.set_index("id")

    b, g = lsq_slide4()
    w = rid.loc["E4_inverse_COVID-19_WIRE-P_s1_n0.1"]
    print("\nSlide 4  COVID-19, 10 % noise, seed 1 (true beta 0.35, gamma 0.0714)")
    print(f"  least squares beta {b:.3f}, gamma {g:.4f};   WIRE-P PINN beta {w.hat_beta:.3f}, gamma {w.hat_gamma:.4f}")

    print("\nSlide 5  parameters of the WIRE-P network")
    from wirep import core, jobs
    import torch
    dis = core.DISEASES["COVID-19"]
    m = core.build_model("WIRE-P", core.LAYERS, jobs._u0(dis, torch.device("cpu")), 0.05, jobs._bw_hint(dis["T"]), 0,
                         torch.device("cpu"))
    n_lin = sum(p.numel() for l in m.lins for p in l.parameters())
    n_act = sum(p.numel() for a in m.acts for p in a.parameters())
    print(f"  {n_lin:,} weights and biases + {n_act:,} activation parameters")

    print("\nSlide 7  forward problem, WIRE-P median error over 10 seeds (%)")
    for dis_, v in e1[e1.act == "WIRE-P"].groupby("disease").mean_rel.median().items():
        print(f"  {dis_:11s} {100 * v:.3f}")

    print("\nSlide 9  inverse problem")
    for a in ("WIRE-P", "Tanh"):
        r = rid.loc[f"E4_inverse_COVID-19_{a}_s7_n0.05"]
        print(f"  example (COVID-19, seed 7, 5 % noise) {a:6s} beta error {r.beta_err:.1f} %")
    t7 = inv[(inv.disease == "COVID-19") & (inv.noise == 0.05) & (inv.act == "Tanh")]
    print(f"  (example = first seed of the list where tanh collapsed and WIRE-P did not; "
          f"tanh collapsed in {(t7.beta_err > 50).sum()} of 10 seeds in this setting)")
    for nz, v in inv[inv.act == "WIRE-P"].groupby("noise")[["beta_err", "gamma_err"]].median().iterrows():
        print(f"  WIRE-P median error, noise {nz:.2f}: beta {v.beta_err:.1f} %, gamma {v.gamma_err:.1f} %")

    print("\nSlide 11  forward problem: error ratio WIRE-P / tanh (geometric mean of 10 paired seeds)")
    p = e1.pivot_table(index=["disease", "seed"], columns="act", values="mean_rel")
    for dis_ in ("Hantavirus", "SARS-2003", "COVID-19"):
        q = p.loc[dis_]
        ratio = float(np.exp(np.log(q["WIRE-P"] / q["Tanh"]).mean()))
        better = [a for a in q.columns if q[a].median() < q["WIRE-P"].median()]
        print(f"  {dis_:11s} ratio {ratio:.2f}  (tanh/WIRE-P = {1 / ratio:.2f})   lower median error than WIRE-P: "
              f"{', '.join(better) if better else 'none'}")

    print("  noisy anchors (E2) and smaller 3x32 network (E3): median error (%) per disease")
    for ex in ("E2_noise", "E3_arch"):
        q = d[d.exp == ex].pivot_table(index=["disease", "noise"], columns="act", values="mean_rel", aggfunc="median") * 100
        for (dis_, nz), r in q.iterrows():
            print(f"    {ex:8s} {dis_:11s} noise {nz:.2f}: " + ", ".join(f"{a} {v:.2f}" for a, v in r.items()))

    print("\nSlide 12  final training loss, WIRE-P < MV-Morlet in paired runs (E1)")
    fl = e1.pivot_table(index=["disease", "seed"], columns="act", values="final_loss")
    print(f"  {(fl['WIRE-P'] < fl['MV-Morlet']).sum()} of {len(fl)}")

    print("\nSlide 13  inverse problem (physics weight 1): failed runs out of 90, Fisher exact test vs WIRE-P")
    f = inv.assign(fail=inv.beta_err > 50).groupby("act").fail.sum()
    for a in ("WIRE-P", "WIRE-P-A", "MV-Morlet", "Tanh", "Sigmoid"):
        pv = "" if a == "WIRE-P" else f"   p = {fisher_exact([[f['WIRE-P'], 90 - f['WIRE-P']], [f[a], 90 - f[a]]])[1]:.1e}"
        print(f"  {a:10s} {int(f[a]):3d}{pv}")
    print("  per seed (30 independent units = 3 diseases x 10 seeds; a seed that fails usually fails at every noise level):")
    k0, n0 = seed_fails(inv, "WIRE-P")
    for a in ("WIRE-P", "WIRE-P-A", "MV-Morlet", "Tanh", "Sigmoid"):
        k, n = seed_fails(inv, a)
        pv = "" if a == "WIRE-P" else f"   p = {fisher_exact([[k0, n0 - k0], [k, n - k]])[1]:.1e}"
        print(f"    {a:10s} {k:2d} of {n} seeds{pv}")
    print("  threshold sensitivity, failed runs (beta error > threshold):")
    for thr in (10, 20, 30, 50):
        c = inv.assign(fail=inv.beta_err > thr).groupby("act").fail.sum()
        print(f"    > {thr:2d} %: " + ", ".join(f"{a} {int(c[a])}" for a in ("WIRE-P", "WIRE-P-A", "MV-Morlet", "Tanh", "Sigmoid")))
    c = inv.assign(fail=inv.gamma_err > 50).groupby("act").fail.sum()
    print("  gamma error > 50 %: " + ", ".join(f"{a} {int(c[a])}" for a in ("WIRE-P", "WIRE-P-A", "MV-Morlet", "Tanh", "Sigmoid")))
    col = inv[(inv.beta_err > 50) & inv.act.isin(["Tanh", "Sigmoid"])]
    print(f"  failed tanh/sigmoid runs with beta_hat < 1e-3 (collapse to zero): {(col.hat_beta < 1e-3).sum()} of {len(col)}"
          f"; of these, gamma_hat < 1e-3 too: {((col.hat_beta < 1e-3) & (col.hat_gamma < 1e-3)).sum()}")

    print("\nSlide 14  fairness check: failed runs out of 90 (beta error > 50 %), physics weight 1 (E4) -> 100 (E6)")
    if "E6_inverse_w100" in set(d.exp):
        e6 = d[d.exp == "E6_inverse_w100"]
        for a in ("WIRE-P", "Tanh", "Sigmoid"):
            s4, s6 = inv[inv.act == a], e6[e6.act == a]
            ok4, ok6 = s4[s4.beta_err <= 50], s6[s6.beta_err <= 50]
            f4, f6 = int((s4.beta_err > 50).sum()), int((s6.beta_err > 50).sum())
            print(f"  {a:8s} {f4:3d} -> {f6:3d} of {len(s6)}   median beta error of successful runs "
                  f"{ok4.beta_err.median():.1f} % -> {ok6.beta_err.median():.1f} %   gamma error > 50 %: "
                  f"{int((s4.gamma_err > 50).sum())} -> {int((s6.gamma_err > 50).sum())}")
        k0, n0 = seed_fails(e6, "WIRE-P")
        for a in ("Tanh", "Sigmoid"):
            k, n = seed_fails(e6, a)
            print(f"  E6 per seed: WIRE-P {k0} of {n0} vs {a} {k} of {n} failing seeds, Fisher exact p = "
                  f"{fisher_exact([[k0, n0 - k0], [k, n - k]])[1]:.2g}")
        print("  (counting the 90 runs as independent would overstate significance: failures repeat across noise levels)")
    else:
        print("  no E6 rows in the table")

    print("\nSlide 15  real data (1978), median of 10 seeds")
    ls = lsq_real()
    print(f"  {'Least squares':13s} RMSE fit {ls['rmse_fit']:5.1f}  RMSE forecast {ls['rmse_fcst']:5.1f}  R0 {ls['R0']:5.1f}"
          f"   (beta {ls['beta']:.2f}, sigma {ls['sigma']:.3f}, gamma {ls['gamma']:.3f})")
    mm = real.groupby("act")[["rmse_train", "rmse_test", "R0", "ode_rmse_train", "ode_rmse_test", "hat_sigma"]].median()
    for a in ("WIRE-P", "WIRE-P-A", "Fourier", "SIREN", "MV-Morlet", "Tanh"):
        r = mm.loc[a]
        print(f"  {a:13s} RMSE fit {r.rmse_train:5.1f}  RMSE forecast {r.rmse_test:5.1f}  R0 {r.R0:5.1f}   "
              f"ODE with learned rates: fit {r.ode_rmse_train:5.1f}, forecast {r.ode_rmse_test:5.1f};  sigma {r.hat_sigma:.3g}")
    wr = real[real.act == "WIRE-P"]
    print(f"  WIRE-P R0 per seed: {', '.join(f'{v:.1f}' for v in wr.R0)}")
    print("  R0 profile: least squares with sigma fixed (R0 is weakly identified by 10 data points)")
    for s_, r0, rm in lsq_real_profile():
        print(f"    sigma {s_:7.2f}  R0 {r0:5.1f}  RMSE fit {rm:5.1f}")

    print("\nSlide 16  training time, WIRE-P / tanh (median wall-clock seconds on shared hardware)")
    for e in ("E1_main", "E4_inverse", "E5_real"):
        a, b_ = d[(d.exp == e) & (d.act == "WIRE-P")], d[(d.exp == e) & (d.act == "Tanh")]
        line = f"  {e:11s} all runs {a.time.median() / b_.time.median():.1f} x"
        if "device" in d:
            ac, bc = a[a.device == "cpu"], b_[b_.device == "cpu"]
            if len(ac) and len(bc):
                line += f";   same device (CPU only, {len(ac)} vs {len(bc)} runs) {ac.time.median() / bc.time.median():.1f} x"
        print(line)

    print("\nSlide 20  phase ablation: error WIRE-P(phi=0) / WIRE-P, 30 paired runs")
    ph = (p["WIRE-P(phi=0)"] / p["WIRE-P"])
    print(f"  WIRE-P lower in {(ph > 1).sum()} of {len(ph)}; geometric-mean ratio per disease: "
          + ", ".join(f"{k} {np.exp(np.log(v).mean()):.1f}" for k, v in ph.groupby(level=0)))
    pa = (p["WIRE-P-A"] / p["WIRE-P"])
    print("  zero-mean WIRE-P-A / WIRE-P, geometric mean per disease: "
          + ", ".join(f"{k} {np.exp(np.log(v).mean()):.2f}" for k, v in pa.groupby(level=0)))


# ── figures ───────────────────────────────────────────────────────────────
def figures():
    import runpy
    if not os.path.isdir(os.path.join(HERE, "results", "E1_main")):
        print("Raw per-run files not found: only the figures made from the summary table will be built.\n"
              "For all figures download the release asset first (see README, step 2).")
    runpy.run_path(os.path.join(HERE, "build", "result_figs.py"), run_name="__main__")


# ── retraining ────────────────────────────────────────────────────────────
def train(device_name, real):
    import torch
    from wirep import core
    from wirep.jobs import run_job, job_id
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dev = torch.device(device_name)
    root = os.path.join(HERE, "results_quick")
    figdir = os.path.join(HERE, "figs", "quick")
    os.makedirs(figdir, exist_ok=True)
    d = pd.read_csv(CSV).set_index("id")

    jobs = [dict(exp="E4_inverse", kind="inverse", disease="COVID-19", act=a, seed=7, noise=0.05)
            for a in ("Tanh", "WIRE-P")]
    if real:
        jobs.append(dict(exp="E5_real", kind="real", disease="BoardingSchool-1978", act="WIRE-P", seed=42))

    res = {}
    torch.set_num_threads(4)  # the stored CPU runs used 4 threads per worker (run_all.sh)
    for j in jobs:
        jid = job_id(j)
        cached = os.path.join(root, j["exp"], jid + ".json")
        if os.path.exists(cached):
            print(f"{jid}: using the earlier rerun in {cached} (delete results_quick/ to train again)", flush=True)
        else:
            print(f"training {jid} on {dev} ...", flush=True)
        t0 = time.time()
        res[jid] = run_job(j, root, dev)
        print(f"  done in {time.time() - t0:.0f} s", flush=True)

    print("\nrerun vs stored result of the same run")
    for jid, r in res.items():
        s = d.loc[jid]
        if r["job"]["kind"] == "inverse":
            print(f"  {jid}\n    beta: rerun {r['rates']['beta']:.4f} (error {r['beta_err']:.1f} %)   "
                  f"stored {s.hat_beta:.4f} (error {s.beta_err:.1f} %)   true {core.DISEASES['COVID-19']['beta']}")
            print(f"    gamma: rerun {r['rates']['gamma']:.4f}   stored {s.hat_gamma:.4f}   "
                  f"true {core.DISEASES['COVID-19']['gamma']:.4f}")
            print(f"    outcome: rerun {'collapsed' if r['beta_err'] > 50 else 'success'}, "
                  f"stored {'collapsed' if s.beta_err > 50 else 'success'}")
            if (r["beta_err"] > 50) != (s.beta_err > 50):
                print("    note: outcome differs from the stored run. In this setting tanh collapses in 6 of 10 seeds and WIRE-P "
                      "in 0 of 10, so a rerun on other hardware can land on the other side; the slide numbers are counts "
                      "over 90 runs (python reproduce.py numbers).")
        else:
            print(f"  {jid}\n    R0: rerun {r['R0']:.1f}  stored {s.R0:.1f};  RMSE fit rerun {r['rmse_train']:.1f}  "
                  f"stored {s.rmse_train:.1f};  RMSE forecast rerun {r['rmse_test']:.1f}  stored {s.rmse_test:.1f}")

    # slide-9 figure from the rerun
    dis = core.DISEASES["COVID-19"]
    z = {a: np.load(os.path.join(root, "E4_inverse", f"E4_inverse_COVID-19_{a}_s7_n0.05.npz")) for a in ("WIRE-P", "Tanh")}
    t = z["WIRE-P"]["t"]
    ref = core.solve(dis, t) / dis["N"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, k, nm in zip(axes, (0, 2, 3), ("Susceptible $s(t)$", "Infectious $i(t)$ (observed)", "Recovered $r(t)$")):
        ax.plot(t, ref[:, k], color="k", lw=2.4, label="Reference")
        for a, c, ls in (("WIRE-P", "#1a6eb5", "--"), ("Tanh", "#7f7f7f", ":")):
            r = res[f"E4_inverse_COVID-19_{a}_s7_n0.05"]
            ax.plot(t, z[a]["pred"][:, k] / dis["N"], color=c, lw=1.5, ls=ls,
                    label=f"{a} rerun ($\\hat\\beta$ error {r['beta_err']:.1f}%)")
        ax.set_title(nm)
        ax.set_xlabel("Day")
    axes[0].set_ylabel("Fraction of population")
    axes[1].legend(fontsize=7.5, loc="upper right")
    fig.tight_layout()
    out = os.path.join(figdir, "rerun_inverse_reconstruction.png")
    fig.savefig(out, dpi=200)
    print("\nfigure:", out, "(compare with figs/results/fig_inverse_reconstruction.png, slide 9)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["numbers", "figures", "train"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--real", action="store_true")
    a = ap.parse_args()
    {"numbers": numbers, "figures": figures, "train": lambda: train(a.device, a.real)}[a.what]()
