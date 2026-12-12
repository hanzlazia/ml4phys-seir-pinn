"""Build results/all_results.csv (one row per run) from the per-run files results/E*/<id>.json.

    python build/collect_results.py
"""
import glob
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "results")
EXP_ORDER = ["E1_main", "E2_noise", "E3_arch", "E4_inverse", "E5_real", "E6_inverse_w100"]


def row(r):
    j = r["job"]
    out = dict(exp=j["exp"], disease=j["disease"], act=j["act"], seed=j["seed"], noise=j.get("noise", 0.0),
               id=r["id"], time=r["train_time"], lbfgs=r["lbfgs_evals"], final_loss=r["final_loss"])
    for k in ("mean_rel", "peak_err", "peak_day_err", "phys_res"):
        out[k] = r.get(k)
    for c in "SEIR":
        out[f"rel_{c}"] = r[c]["rel"] if c in r else None
        out[f"r2_{c}"] = r[c]["r2"] if c in r else None
    out.update(hat_beta=r["rates"]["beta"], hat_sigma=r["rates"]["sigma"], hat_gamma=r["rates"]["gamma"])
    for k in ("beta_err", "gamma_err", "R0", "R0_err", "rmse_train", "rmse_test", "ode_rmse_train",
              "ode_rmse_test", "pinn_vs_ode_rel"):
        out[k] = r.get(k)
    out["w_phys"] = j.get("w_phys", 1000.0 if j["kind"] == "real" else 1.0)
    out["device"] = r.get("device")
    return out


if __name__ == "__main__":
    rows = [row(json.load(open(f, encoding="utf-8"))) for f in glob.glob(os.path.join(ROOT, "E*", "*.json"))]
    df = pd.DataFrame(rows)
    df["_o"] = df.exp.map({e: i for i, e in enumerate(EXP_ORDER)})
    df = df.sort_values(["_o", "id"]).drop(columns="_o")
    sys.path.insert(0, os.path.join(HERE, ".."))
    from wirep.experiments import all_jobs
    n_jobs = len(all_jobs())
    out = os.path.join(ROOT, "all_results.csv")
    if len(df) != n_jobs:
        # never replace the shipped table with an incomplete one
        out = os.path.join(ROOT, "all_results_partial.csv")
        print(f"only {len(df)} of {n_jobs} runs found: writing {os.path.basename(out)} instead of all_results.csv")
    df.to_csv(out, index=False)
    print(f"{len(df)} runs ->", os.path.abspath(out))
    print(df.exp.value_counts().sort_index().to_string())
