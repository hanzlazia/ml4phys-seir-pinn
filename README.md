<div align="center">

# Physics-informed neural networks for the SEIR epidemic model with a wavelet activation (WIRE-P)

[![Reproduce](https://github.com/hanzlazia/ml4phys-seir-pinn/actions/workflows/reproduce.yml/badge.svg)](https://github.com/hanzlazia/ml4phys-seir-pinn/actions/workflows/reproduce.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](requirements.txt)
[![Training runs](https://img.shields.io/badge/training%20runs-1%2C520-1E5AA8)](results/all_results.csv)
[![Raw data](https://img.shields.io/badge/raw%20data-release%20v1.1-2EA44F)](https://github.com/hanzlazia/ml4phys-seir-pinn/releases/tag/v1.1)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow)](LICENSE)

[**Slides (PDF)**](slides/SEIR_PINN_Hanzla_ML4Physics.pdf) &nbsp;·&nbsp; [**Quick start**](#quick-start) &nbsp;·&nbsp; [**Reproduce the slides**](#check-the-slides-from-seconds-to-days) &nbsp;·&nbsp; [**Results table**](results/all_results.csv) &nbsp;·&nbsp; [**Raw data**](https://github.com/hanzlazia/ml4phys-seir-pinn/releases/tag/v1.1)

<img src="figs/results/model_architecture_inverse.png" width="90%" alt="Inverse-problem PINN: time in, S, E, I, R out; only I(t) is compared with data; beta and gamma are trainable">

<sub>The inverse problem: one network maps time to S, E, I, R; only I(t) is compared with data, and β, γ are trained together with the weights.</sub>

</div>

| | |
|---|---|
| **Presenter** | Muhammad Hanzla, Department of Physics, Sungkyunkwan University |
| **Course** | Machine Learning for Physics Research, final project (14 December 2026) |
| **Project title** | Physics-informed neural networks for the SEIR epidemic model with a wavelet activation (WIRE-P) |

<details>
<summary><b>Contents</b></summary>

- [Question](#question)
- [Main findings](#main-findings)
- [Quick start](#quick-start)
- [Check the slides: from seconds to days](#check-the-slides-from-seconds-to-days)
- [Pipeline](#pipeline)
- [Repository](#repository)
- [Environment](#environment)
- [Data](#data)
- [Citation](#citation)
- [License](#license)

</details>

## Question

Can a neural network that has to obey the SEIR equations learn an outbreak from noisy counts of infected people (one point every 2 days; σ, N and the starting values E₀, I₀ are given), and recover what is never observed (the rates β, γ and the S, E, R compartments)? Does the activation function decide whether this works?

## Main findings

| | Result |
|---|---|
| Inverse problem (learn β, γ from noisy I(t)), physics weight 1 | failed runs out of 90: **WIRE-P 3**, WIRE-P-A 6, MV-Morlet 51, tanh 54, sigmoid 60; per seed (30 independent units): WIRE-P 3 vs 19 – 22, Fisher p ≤ 4 × 10⁻⁵ |
| Same, physics weight 100 (fairness check, E6) | failed runs out of 90: **WIRE-P 0**, tanh 11, sigmoid 66; per seed WIRE-P 0 vs tanh 4 of 30, p = 0.11 (not significant) |
| Forward problem (equations + 24 exact samples of S, E, I, R) | lowest error on Hantavirus and COVID-19 (about 1.7 × lower than tanh); on SARS-2003 WIRE-P is only 5th of 11 (sigmoid, MV-Morlet, tanh and MV-Morlet+ have lower median error). All errors are 0.05 – 0.2 %; with 2 – 5 % noisy anchors (E2) all activations are equal, and with a smaller 3 × 32 network (E3) WIRE-P ≈ MV-Morlet |
| Real data (1978 boarding-school influenza) | WIRE-P lands on the best least-squares fit (R₀ 14.2 vs 13.4, in 9 of 10 seeds), as do Fourier features and WIRE-P-A. But R₀ is weakly identified by 10 points: least squares with σ fixed large gives R₀ 3.8 at RMSE 14.1 (vs 11.9), so matching least squares is not proof of the true R₀. SIREN forecasts best; no method forecasts the last 4 days well |
| Phase ablation | lower error with the tied phase in 29 of 30 paired runs |
| Cost | WIRE-P is 3 to 8 × slower than tanh in wall-clock time on shared, mixed CPU/GPU hardware; on the same CPU (inverse problem) 5.7 × |

<p align="center">
  <img src="figs/results/fig_failure_rate.png" width="49%" alt="Failed inverse runs per activation, physics weight 1">
  <img src="figs/results/fig_physics_weight.png" width="49%" alt="Failed inverse runs, physics weight 1 vs 100">
</p>
<p align="center"><sub>Left: failed inverse runs (β more than 50 % wrong) with the default physics weight. Right: the same 90 settings with physics weight 100.</sub></p>

**Limits, stated plainly.**
- With the default physics weight (1) most failed tanh and sigmoid runs (98 of 114) collapse to β̂ ≈ 0 and γ̂ ≈ 0 (all 98): they fit I(t) and give up on the equations. With weight 100 (E6) tanh is mostly rescued (54 → 11 failures; successful runs: median β error 0.7 % vs 0.6 % for WIRE-P), sigmoid is not (60 → 66), and WIRE-P has 0 failures. The 11 tanh failures come from only 4 of 30 seeds (a failing seed fails at every noise level), so the fair test is per seed: 0/30 vs 4/30, Fisher p = 0.11, not significant. So for tanh the large gap at weight 1 comes mainly from the weak physics term, not from the activation. Weight 100 was run for WIRE-P, tanh and sigmoid only (not WIRE-P-A or MV-Morlet).
- "Failed" means β̂ more than 50 % wrong. The picture is the same at 20 % (WIRE-P 9 failures, the others 54 to 62) and 30 %; `python reproduce.py numbers` prints 10, 20, 30 and 50 %. γ̂ is more than 50 % wrong in 9 of 90 WIRE-P runs; WIRE-P's median γ error is 3 % (clean), 5 % (5 % noise), 19 % (10 % noise).
- The initial guess β = 0.2, γ = 0.1 is the same for every disease; for SARS-2003 γ = 0.1 is the true value.
- The inverse hyper-parameters (physics weight 1, rate learning rate × 50) were not tuned per activation, and WIRE-P has 1,280 more trainable parameters than tanh (a parameter-matched control, MV-Morlet+, exists for the forward problem only).
- All significance tests count seeds (3 diseases × 10 seeds = 30 units per activation), not runs: the same seeds tend to fail at all three noise levels.
- The zero-mean variant WIRE-P-A fails 6 of 90 runs against 3 of 90 for WIRE-P (p = 0.5): wavelet admissibility does not explain the result. The phase ablation (WIRE-P without φ) was run on the forward problem only.
- The forward problem gives the network 24 noise-free samples of all four compartments, so it is a benchmark of fit + physics, not a pure ODE solve.
- On this small, known model classical least squares is more accurate and faster than any PINN. On the 1978 data the ODE re-integrated with WIRE-P's learned rates fits worse (RMSE 14.3) than least squares (11.9), and the counts are pupils confined to bed, which is not exactly the I compartment.

## Quick start

```bash
git clone https://github.com/hanzlazia/ml4phys-seir-pinn
cd ml4phys-seir-pinn
pip install -r requirements.txt
python reproduce.py numbers     # every number on the slides, in seconds
python reproduce.py figures     # the result figures, about 1 min
```

The same two commands run on a clean Linux machine after every push ([Reproduce workflow](https://github.com/hanzlazia/ml4phys-seir-pinn/actions/workflows/reproduce.yml)); the job summary shows the printed numbers.

## Check the slides: from seconds to days

The slides do not require rerunning all 1,520 trainings. Four levels, each a superset of the one before:

| Level | Command | Time | What it reproduces |
|---|---|---|---|
| 1 | `python reproduce.py numbers` | seconds, CPU | the result numbers on the slides, slide by slide, computed from `results/all_results.csv` (one row per run), plus the least-squares fits of slides 4 and 15 |
| 2 | `python reproduce.py figures` | about 1 min, CPU | every result figure of the slides; without the raw files only the figures made from the table (failure rates, physics weight, error ratios, phase ablation, schedule, activation) |
| 3 | `python reproduce.py train` | about 70 min, CPU (tanh 12 min, WIRE-P 58 min) | retrains the slide-9 example from scratch (COVID-19, seed 7, 5 % noise: WIRE-P succeeds, tanh collapses) and compares it with the stored run (checked on a CPU: same β, γ and outcome to the printed digits); `--real` adds WIRE-P on the 1978 data (slide 15, about 50 min more); `--device cuda` for a GPU |
| 4 | `bash run_all.sh` | several days, GPU + CPU | the whole study, 1,520 runs; finished runs are skipped |

**Level 2 with all figures.** The curve figures (training loss, forward and inverse solutions, real data) need the raw per-run files (about 130 MB), stored as a release asset of this repository:

```bash
curl -L -o raw.zip https://github.com/hanzlazia/ml4phys-seir-pinn/releases/download/v1.1/seir_pinn_raw_results.zip
unzip raw.zip -d results/          # gives results/E1_main ... results/E6_inverse_w100
python reproduce.py figures        # -> figs/results/*.png, pixel-identical to the slide images
python build/make_figs.py          # -> figs/*.png (slides 2-4, QR code); why_*.png need the raw files
python build/collect_results.py    # optional: rebuilds results/all_results.csv from the per-run files
```

In Windows PowerShell use `curl.exe -L -o raw.zip <url>` and `Expand-Archive raw.zip -DestinationPath results`, or download the zip from the release page and extract it into `results/`.

Figures were made on Windows with the tested versions below. With other library versions or fonts (the explainer figures use Segoe UI, DejaVu Sans elsewhere) a figure can differ in pixels but not in content. `why_nn.png` (slide 4) trains a small float32 network and is not bit-identical between machines.

<details>
<summary><b>What a single rerun can and cannot show</b></summary>

A rerun (level 3) follows the same code, data, seed and training schedule, but it is not bit-identical to the stored run: floating-point sums are evaluated in a different order on another CPU, thread count or GPU, and differences in the last digit grow over 11,000 training steps. The stored runs themselves were made on a mix of CPUs and one GPU (column `device` of the table). What a rerun confirms is the outcome (WIRE-P recovers β within a few percent, tanh collapses to β̂ ≈ 0) and the size of the error; the exact digits on the slides are medians or counts over 10 to 90 runs and come from the table (level 1). In the slide-9 setting tanh collapses in 6 of 10 seeds and WIRE-P in 0 of 10, so a single rerun of tanh on other hardware can land on the other side; `reproduce.py train` says so when that happens. The slide-9 example is the first seed of the list where tanh collapsed and WIRE-P did not; the forward-solution figure (slide 7) shows seed 42, the first seed of the list (for COVID-19 it is also the best of 10).

</details>

<details>
<summary><b>Where each slide comes from</b></summary>

| Slide | Content | Made by |
|---|---|---|
| 2, 3, 4 | SEIR flow, observed vs hidden, why a PINN | `build/make_figs.py` (slide 4 needs the raw files); numbers: `reproduce.py numbers` |
| 5, 8 | architecture (forward, inverse) | `build/make_architecture.py`, `build/make_architecture_inverse.py` |
| 6 | training schedule | `build/result_figs.py` (`fig_schedule`) |
| 7 | forward solution, median errors | `fig_forward_wirep`; numbers: `reproduce.py numbers` |
| 9 | inverse reconstruction, median β errors | `fig_inverse_reconstruction`; rerun: `reproduce.py train` |
| 11 | error ratios (forest plot) | `fig_forest_ratio` |
| 12 | training loss | `fig_loss_wirep_morlet` |
| 13 | failed runs, physics weight 1 | `fig_failure_rate` |
| 14 | failed runs, physics weight 1 vs 100 | `fig_physics_weight` |
| 15 | 1978 boarding-school data | `fig_real_boarding_school`; rerun: `reproduce.py train --real` |
| backup | activation, phase ablation, hyper-parameters | `fig_activation_admissibility`, `fig_phase_pairs`; `wirep/core.py` |

The deck itself is built by `python build/make_deck.py` from these figures.

</details>

## Pipeline

```mermaid
flowchart LR
    A["wirep/experiments.py<br/>1,520 runs, E1 to E6"] --> B["wirep/core.py<br/>PINN, activations, training"]
    B --> C[("per-run files<br/>release v1.1")]
    C --> D["build/collect_results.py"]
    D --> E[("results/all_results.csv")]
    E --> F["reproduce.py numbers"]
    E --> G["reproduce.py figures"]
    C -.->|curve figures| G
    G --> H["figs/results/*.png"]
    H --> I["build/make_deck.py"]
    I --> J["slides/*.pptx, *.pdf"]
```

## Repository

| Path | Content |
|---|---|
| `slides/` | Presentation (`.pptx` and `.pdf`) |
| `reproduce.py` | Levels 1 to 3 above |
| `wirep/` | Model, activations, losses, training (`core.py`), problem set-up (`jobs.py`), real data (`data.py`), experiment list (`experiments.py`) and worker |
| `results/all_results.csv` | Summary of all 1,520 training runs (one row per run; `time` = training seconds, `lbfgs` = L-BFGS function evaluations, `device`, `w_phys` = physics weight) |
| `build/result_figs.py` | Every result figure in the slides (`figs/results/`) |
| `build/collect_results.py` | Builds `results/all_results.csv` from the per-run files |
| `build/make_architecture.py`, `build/make_architecture_inverse.py` | Architecture figures |
| `build/make_figs.py` | Explanatory figures (SEIR flow, observed vs hidden, why a PINN, QR code) |
| `build/make_deck.py` | Builds the slide deck from the figures |
| `run_all.sh` | Reruns the full study (8 GPU + 4 CPU workers) |
| `.github/workflows/reproduce.yml` | Runs levels 1 and 2 on a clean Linux machine after every push |
| `CITATION.cff` | Citation metadata (GitHub "Cite this repository") |

### Experiments (1,520 runs)

| | What is tested | Runs |
|---|---|---|
| E1 | forward problem: 11 activations × 3 diseases × 10 seeds | 330 |
| E2 | forward problem with 2 % and 5 % noise in the data: 4 activations | 240 |
| E3 | smaller network (3 × 32): 4 activations | 120 |
| E4 | inverse problem, find β, γ from I(t): 5 activations × 3 diseases × 3 noise levels × 10 seeds | 450 |
| E5 | real data, 1978 boarding-school influenza: 11 activations × 10 seeds | 110 |
| E6 | E4 with physics weight 100 instead of 1: WIRE-P, tanh, sigmoid | 270 |

## Environment

Tested with Python 3.12, PyTorch 2.14 (CUDA 13), NumPy 2.5, SciPy 1.18, pandas 3.0, Matplotlib 3.11, python-pptx 1.0, qrcode 8. All computations use float64. Levels 1 and 2 need only a CPU; levels 3 and 4 run on a CPU or a CUDA GPU.

```bash
pip install -r requirements.txt
```

## Data

- Forward and inverse problems use synthetic data generated by the code: the SEIR solution from `scipy.integrate.odeint` (rtol = atol = 1e-13) at the parameters in `wirep/core.py` (`DISEASES`), with multiplicative noise where stated.
- Real data: daily number of pupils confined to bed, influenza outbreak in an English boarding school, January 1978 (BMJ 1978;1:587; also `influenza_england_1978_school` in the R package `outbreaks`). The 14 counts are in `wirep/data.py`.

## Citation

GitHub shows a **Cite this repository** button (from [`CITATION.cff`](CITATION.cff)):

```bibtex
@software{hanzla_2026_seir_pinn,
  author  = {Hanzla, Muhammad},
  title   = {Physics-informed neural networks for the SEIR epidemic model with a wavelet activation (WIRE-P)},
  year    = {2026},
  version = {1.1},
  url     = {https://github.com/hanzlazia/ml4phys-seir-pinn}
}
```

## License

[MIT](LICENSE)
