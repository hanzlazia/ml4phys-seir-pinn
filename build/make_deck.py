"""Deck: problem -> our solution (PINN + WIRE-P) -> comparison of activations -> summary. Result figures from build/result_figs.py, one per slide.
    python build/make_deck.py   ->  slides/SEIR_PINN_Hanzla_ML4Physics.pptx
"""
import os
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
FIG = os.path.join(ROOT, "figs")
OUT = os.environ.get("DECK_OUT") or os.path.join(ROOT, "slides", "SEIR_PINN_Hanzla_ML4Physics.pptx")
REPO_URL = "github.com/hanzlazia/ml4phys-seir-pinn"
TITLE = "Physics-informed neural networks for the SEIR epidemic model with a wavelet activation (WIRE-P)"

rgb = lambda h: RGBColor.from_string(h.lstrip("#"))
NAVY, BLUE, RED, INK, MUTED, WHITE, LIGHT = map(rgb, ("#12263A", "#1E5AA8", "#C0392B", "#1F2A33", "#7A8691",
                                                      "#FFFFFF", "#E3ECF7"))
FONT, FONT_B = "Segoe UI", "Segoe UI Semibold"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
_n = [0]
F = lambda n: os.path.join(FIG, n)

# failed inverse runs (beta error > 50 %) per activation and physics weight, read from the results table
import pandas as _pd
_df = _pd.read_csv(os.path.join(ROOT, "results", "all_results.csv"))
def FAILS(exp, act):
    s = _df[(_df.exp == exp) & (_df.act == act)]
    assert len(s) == 90, f"{exp} {act}: {len(s)} runs in results/all_results.csv, expected 90"
    return int((s.beta_err > 50).sum())
def MED_BETA(exp, act, ok_only=True):
    s = _df[(_df.exp == exp) & (_df.act == act)]
    assert len(s) == 90, f"{exp} {act}: {len(s)} runs in results/all_results.csv, expected 90"
    s = s[s.beta_err <= 50] if ok_only else s
    return float(s.beta_err.median())
def SEEDF(exp, act):
    # seed-groups (disease x seed) with a failed run; failures repeat across noise levels, so these are the independent units
    s = _df[(_df.exp == exp) & (_df.act == act)].assign(f=lambda x: x.beta_err > 50).groupby(["disease", "seed"]).f.any()
    assert len(s) == 30
    return int(s.sum())
def SEED_P(exp, a, b="WIRE-P"):
    from scipy.stats import fisher_exact
    ka, kb = SEEDF(exp, a), SEEDF(exp, b)
    return fisher_exact([[kb, 30 - kb], [ka, 30 - ka]])[1]
def SCI(x):
    # 3.3e-05 -> "3 × 10⁻⁵" (rounded up, so "p ≤" stays true)
    import math
    e = math.floor(math.log10(x)); m = math.ceil(x / 10 ** e)
    if m == 10: m, e = 1, e + 1
    return f"{m} × 10" + "".join("⁰¹²³⁴⁵⁶⁷⁸⁹⁻"["0123456789-".index(c)] for c in str(e))
P = lambda n: os.path.join(FIG, "results", n)


def text(s, x, y, w, h, t, size=16, bold=False, color=INK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         font=FONT, italic=False, spacing=None):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.03); tf.margin_top = tf.margin_bottom = Inches(0.01)
    for i, ln in enumerate(t if isinstance(t, list) else [t]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if spacing:
            p.space_after = Pt(spacing)
        for k, part in enumerate(ln.split("**")):
            if part:
                r = p.add_run(); r.text = part
                f = r.font; f.size = Pt(size); f.italic = italic; f.color.rgb = color
                f.name = FONT_B if (bold or k % 2) else font
    return tb


def pic(s, path, x, y, w=None, h=None):
    if not os.path.exists(path):
        print("MISSING", path); return
    im = Image.open(path); ar = im.width / im.height
    if w and h:
        if w / h > ar:
            nw = h * ar; x += (w - nw) / 2; w, h = nw, None
        else:
            nh = w / ar; y += (h - nh) / 2; h = None
    kw = {}
    if w: kw["width"] = Inches(w)
    if h: kw["height"] = Inches(h)
    return s.shapes.add_picture(path, Inches(x), Inches(y), **kw)


def bullets(s, x, y, w, h, items, size=17, space=12):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space)
        r = p.add_run(); r.text = "•  "; r.font.size = Pt(size); r.font.color.rgb = BLUE; r.font.name = FONT
        for k, part in enumerate(it.split("**")):
            if part:
                r = p.add_run(); r.text = part; r.font.size = Pt(size); r.font.color.rgb = INK
                r.font.name = FONT_B if k % 2 else FONT
    return tb


def table(s, x, y, colw, rows, size=15, rowh=0.44, hl=None, left=1):
    for i, row in enumerate(rows):
        if i == hl:
            sh = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x - 0.05), Inches(y + i * rowh), Inches(sum(colw) + 0.1), Inches(rowh))
            sh.fill.solid(); sh.fill.fore_color.rgb = LIGHT; sh.line.fill.background(); sh.shadow.inherit = False
        xx = x
        for j, c in enumerate(row):
            text(s, xx, y + i * rowh, colw[j], rowh, c, size=size, bold=(i == 0 or i == hl),
                 color=MUTED if i == 0 else INK, align=PP_ALIGN.LEFT if j < left else PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
            xx += colw[j]
        if i == 0:
            ln = s.shapes.add_connector(1, Inches(x), Inches(y + rowh), Inches(x + sum(colw)), Inches(y + rowh))
            ln.line.color.rgb = rgb("#C9D2DA")


def slide(title, notes="", part=None):
    """part = small blue label above the title (where we are in the story); no footer, only the slide number"""
    s = prs.slides.add_slide(BLANK); _n[0] += 1
    if part:
        text(s, 0.55, 0.32, 12.2, 0.32, part.upper(), size=12, bold=True, color=BLUE)
    text(s, 0.55, 0.62, 12.2, 0.8, title, size=28, bold=True, color=NAVY)
    text(s, 12.2, 7.05, 0.6, 0.3, str(_n[0]), size=10, color=MUTED, align=PP_ALIGN.RIGHT)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def caption(s, x, y, w, t):
    """one line under a figure that says how to read it"""
    text(s, x, y, w, 0.35, t, size=13, color=MUTED, align=PP_ALIGN.CENTER)


def wide(title, fig, cap, points, notes="", part=None, fig_h=3.9, size=17):
    """figure across the slide, how-to-read line, points underneath"""
    s = slide(title, notes, part)
    y = 1.55
    pic(s, fig, 0.55, y, w=12.25, h=fig_h)
    caption(s, 0.55, y + fig_h + 0.05, 12.25, cap)
    bullets(s, 0.75, y + fig_h + 0.5, 12.0, 7.0 - (y + fig_h + 0.5), points, size=size, space=6)
    return s


def side(title, fig, cap, points, notes="", part=None, fig_w=7.6, size=17):
    """figure on the left with how-to-read line, points on the right"""
    s = slide(title, notes, part)
    pic(s, fig, 0.45, 1.55, w=fig_w, h=4.95)
    caption(s, 0.45, 6.55, fig_w, cap)
    bullets(s, fig_w + 0.85, 1.85, 12.8 - fig_w - 0.85, 5.0, points, size=size, space=14)
    return s


A, B, C, D = "Part 1 · The problem", "Part 2 · Our solution: a PINN with the WIRE-P activation", \
             "Part 3 · Comparison: same network, different activations", "Part 4 · Summary"

# ═══════════════════════════════════════════════ 1 cover
s = prs.slides.add_slide(BLANK); _n[0] += 1
pic(s, os.path.join(ROOT, "assets", "skku_logo.jpeg"), 0.55, 0.45, h=1.0)
text(s, 0.75, 2.2, 11.5, 0.4, "Machine Learning for Physics Research  ·  Final project", size=15, color=MUTED)
text(s, 0.75, 2.7, 11.8, 1.8, ["Physics-informed neural networks for the SEIR", "epidemic model with a wavelet activation (WIRE-P)"],
     size=34, bold=True, color=NAVY)
text(s, 0.75, 4.9, 8, 0.45, "Muhammad Hanzla", size=20, bold=True)
text(s, 0.75, 5.38, 8, 0.4, "Department of Physics, Sungkyunkwan University", size=15, color=MUTED)
text(s, 0.75, 6.4, 8, 0.4, "14 December 2026", size=13, color=MUTED)
s.notes_slide.notes_text_frame.text = ("Story: first the physics problem, then how we solved it with a PINN, then a fair comparison "
                                       "of activation functions on the same network.")

# ═══════════════════════════════════════════════ 2 SEIR model
s = slide("How an epidemic spreads: the SEIR model",
          "People move from one group to the next. beta: how fast the infection is passed on; sigma: 1 / incubation time; "
          "gamma: 1 / recovery time. Four coupled nonlinear ODEs.", A)
pic(s, F("seir_flow.png"), 1.9, 1.55, w=9.5, h=2.5)
eq = [("dS/dt", "= − β S I"), ("dE/dt", "= β S I − σ E"), ("dI/dt", "= σ E − γ I"), ("dR/dt", "= γ I")]
for k, (l, r) in enumerate(eq):
    text(s, 1.0, 4.35 + k * 0.6, 1.4, 0.5, l, size=22, font="Cambria Math", italic=True, color=NAVY)
    text(s, 2.4, 4.35 + k * 0.6, 3.6, 0.5, r, size=22, font="Cambria Math", italic=True, color=NAVY)
bullets(s, 6.6, 4.4, 6.2, 2.5, ["**S** healthy, **E** infected but not yet sick, **I** sick, **R** recovered",
                                "**β** spreading rate, **σ** 1 / incubation time, **γ** 1 / recovery time",
                                "Three diseases tested: Hantavirus (slow), SARS-2003, COVID-19 (fast)"], size=16, space=10)

# ═══════════════════════════════════════════════ 3 the problem
side("The problem: we only see the sick people", F("observed_hidden.png"),
     "Dots: the only data we get.  Dashed lines: what we must find.", [
         "In a real outbreak only **I(t)** is counted, and the counts are noisy",
         "**S, E, R** are never measured",
         "The rates **β, γ** are unknown",
         "Goal: find **β, γ** and the hidden **S, E, R** from I(t)  (σ, N and the starting values are known)"],
     "Data are synthetic, made with an accurate ODE solver, so the true answer is known and we can measure the error.", A, fig_w=6.9)

# ═══════════════════════════════════════════════ 4 why PINN
s = slide("Why a physics-informed neural network?",
          "Same noisy COVID-19 data in all three panels. Least squares is excellent here because the model is known and small: beta 0.353 "
          "vs true 0.35. A plain network fits the points but says nothing about the hidden compartments. The PINN gives everything in one "
          "training, here beta 0.406 with 10 percent noise. Honest: on this toy problem least squares wins; the PINN matters when the solver "
          "loop is expensive or part of the physics is unknown.", B)
for k, (t, img) in enumerate([("Least squares", "why_ls.png"), ("Plain neural network", "why_nn.png"), ("Physics-informed NN", "why_pinn.png")]):
    x = 0.55 + k * 4.15
    text(s, x, 1.55, 3.95, 0.4, t, size=17, bold=True, color=BLUE if k == 2 else NAVY, align=PP_ALIGN.CENTER)
    pic(s, F(img), x, 2.0, w=3.95, h=2.75)
bullets(s, 0.75, 5.0, 12.0, 2.0, [
    "**Least squares:** accurate when the model is known (β = 0.353, true 0.35), but re-solves the ODE at every step",
    "**Plain network:** fits the dots, but gives no S, E, R and no rates",
    "**PINN:** data and equations in one loss; β, γ are learned with the weights"], size=16, space=6)

# ═══════════════════════════════════════════════ 5 architecture
side("Our model: a network that must obey the SEIR equations", P("model_architecture.png"),
     "Time goes in, S, E, I, R come out; the loss checks the equations.", [
         "Input: time t;  output: S, E, I, R",
         "4 hidden layers × 64 neurons, activation **WIRE-P** (a wavelet-type function)",
         "Softmax: S + E + I + R = 1;  starting values fixed exactly",
         "Loss = equation error (autograd) + data error",
         "Inverse problem: β, γ are trained together with the weights"],
     "du/dt comes from automatic differentiation. The equation error is checked at collocation points; the data error only at "
     "observed times. 12,868 weights plus 1,280 activation parameters.", B, fig_w=8.0, size=16)

# ═══════════════════════════════════════════════ 6 training
side("Training: Adam first, then L-BFGS", P("fig_schedule.png"),
     "Learning rate and data weight over the 3 training phases.", [
         "Phase 1: Adam 4,000 steps, data weighted strongly",
         "Phase 2: Adam 4,000 steps, data weight goes down to 1",
         "Phase 3: L-BFGS (up to 3,000 steps) for the final accuracy",
         "float64, 6,000 collocation points, 10 seeds per setting"],
     "Same recipe later for every activation, so the comparison is fair.", B, fig_w=7.4)

# ═══════════════════════════════════════════════ 7 forward result
wide("Result: the PINN reproduces the epidemic curve", P("fig_forward_wirep.png"),
     "Black: exact ODE solution.  Blue dashed: our WIRE-P PINN.", [
         "The two curves lie on top of each other for all three diseases",
         "Median error over 10 seeds: **0.05 %** (Hantavirus), **0.17 %** (SARS-2003, COVID-19)",
         "Here the network also gets 24 exact samples of S, E, I, R: a benchmark of fit + physics, not a pure ODE solve"],
     "Forward problem: beta, sigma, gamma known; loss = equations + 24 noise-free anchor points of all four compartments. "
     "Plotted seed 42 (first seed of the list; for COVID-19 it is the best of 10). Median relative L2 error over ten seeds.", B, fig_h=3.4)

# ═══════════════════════════════════════════════ 7b inverse architecture
side("Inverse problem: only I(t) is given, β and γ are learned", P("model_architecture_inverse.png"),
     "Same network. Red dots: the only data.  Red box i(τ): the only output compared with data.", [
         "Data: only I(t), one point every 2 days (150 – 200 points), 0, 5 or 10 % noise; S, E, R never given; σ, N, E₀, I₀ known",
         "β, γ unknown: two extra trainable numbers, start at **0.2 and 0.1** for every disease (for SARS-2003 γ = 0.1 is the true value)",
         "Data loss: only i(t) vs the dots;  physics loss: all four SEIR equations with the current β, γ",
         "One optimiser updates the weights **and** β, γ; after training read β, γ and S, E, R"],
     "Only the correct beta and gamma let the network both fit I(t) and satisfy the equations, so training finds them. "
     "Initial guess error: beta 25 to 43 percent, gamma 40 percent (0 for SARS-2003). "
     "sigma and the starting values are known. 2,000 uniform collocation points.", B, fig_w=8.0, size=16)

# ═══════════════════════════════════════════════ 8 inverse result
wide("Result: from I(t) alone, the PINN finds β and the hidden S, R", P("fig_inverse_reconstruction.png"),
     "Only the middle curve is given to the network.  Black: truth.  Blue: WIRE-P.  Grey dotted: tanh.", [
         "WIRE-P: β error **3.9 %**, hidden S(t) and R(t) on the true curve",
         "Over all runs: median β error **2.5 %** (clean data), **12 %** (10 % noise)",
         "But tanh fits I(t) just as well and still gets β completely wrong → **does the activation matter?**"],
     "COVID-19, 5 percent noise, seed 7: the first seed of the list where tanh collapsed and WIRE-P did not (tanh collapsed in "
     "6 of 10 seeds here). The tanh run is the bridge to part 3: it fits the data perfectly but beta and gamma go to zero. "
     "Not from I(t) alone in the strict sense: sigma, N and the starting values E0, I0 are given.",
     B, fig_h=3.5)

# ═══════════════════════════════════════════════ 9 fair test
s = slide("A fair test: only the activation changes", "Same network, points, optimiser and seeds. A seed fixes the initial "
          "weights, so runs are compared in pairs.", C)
bullets(s, 0.75, 1.65, 12.0, 1.4, [
    "Same architecture, same training, same seeds; we swap only the activation function",
    "11 activations: **WIRE-P**, tanh, sigmoid, ReLU, SIREN, Fourier, MV-Morlet and variants"], size=17, space=8)
table(s, 0.75, 3.05, [1.2, 8.0, 1.5], [
    ["", "What is tested", "Runs"],
    ["E1", "forward problem: 11 activations × 3 diseases × 10 seeds", "330"],
    ["E2", "noise in the data", "240"],
    ["E3", "smaller network", "120"],
    ["E4", "inverse problem: find β, γ from I(t)", "450"],
    ["E5", "real data: 1978 boarding-school influenza", "110"],
    ["E6", "E4 again with a stronger physics term (fairness check)", "270"],
    ["", "**total**", "**1,520**"]], size=15, rowh=0.42, left=2)

# ═══════════════════════════════════════════════ 10 forward comparison
wide("Forward problem: WIRE-P has the lowest error on 2 of 3 diseases", P("fig_forest_ratio.png"),
     "Each dot = error of WIRE-P ÷ error of another activation.  Left of 1 = WIRE-P is better.", [
         "Blue: WIRE-P clearly better,  grey: no real difference,  red: WIRE-P worse",
         "Hantavirus and COVID-19: about **1.7 ×** lower error than tanh",
         "SARS-2003: sigmoid is better; WIRE-P only 5th of 11 by median (grey ones: no real difference)",
         "All errors 0.05 – 0.2 %; noisy anchors: all equal; smaller network: WIRE-P ≈ MV-Morlet"],
     "Error ratio with a 95 percent bootstrap interval over ten seeds. Noisy anchors (E2): 1 - 3 percent error for every activation, "
     "set by the noise. Smaller 3 x 32 network (E3): WIRE-P and MV-Morlet equal. Numbers: python reproduce.py numbers.", C, fig_h=3.7, size=16)

# ═══════════════════════════════════════════════ 11 training loss
wide("Training loss: WIRE-P reaches a lower final loss", P("fig_loss_wirep_morlet.png"),
     "Blue: WIRE-P,  orange: MV-Morlet (mean ± 1σ of 10 seeds).  Grey line: Adam phase 2.  Red line: L-BFGS starts.", [
         "During Adam, MV-Morlet is lower and noisier; WIRE-P falls more smoothly",
         "After L-BFGS starts, WIRE-P drops further and ends **lower on all three diseases** (lower in 24 of 30 paired runs)",
         "A low loss alone is not enough: the next slide shows what really separates them"],
     "Total training loss of the forward problem, mean across seeds with one standard deviation shaded.", C, fig_h=3.65, size=16)

# ═══════════════════════════════════════════════ 12 inverse comparison
side("Inverse problem: with the default loss, the activation decides success", P("fig_failure_rate.png"),
     "Bar = % of runs where β ended more than 50 % wrong.", [
         "Failed runs out of 90:\n**WIRE-P 3**,  WIRE-P-A 6,  MV-Morlet 51,  tanh 54,  sigmoid 60",
         "Others fail even with clean data (blue bars): not a noise problem",
         f"Per seed (failures repeat over noise levels): WIRE-P {SEEDF('E4_inverse', 'WIRE-P')} of 30 seeds vs "
         f"{min(SEEDF('E4_inverse', a) for a in ('MV-Morlet', 'Tanh', 'Sigmoid'))} – {max(SEEDF('E4_inverse', a) for a in ('MV-Morlet', 'Tanh', 'Sigmoid'))}, "
         f"Fisher p ≤ {SCI(max(SEED_P('E4_inverse', a) for a in ('MV-Morlet', 'Tanh', 'Sigmoid')))} (WIRE-P-A: p = {SEED_P('E4_inverse', 'WIRE-P-A'):.1f})",
         "Same picture with a 20 % threshold (WIRE-P 9, others 54 – 62); γ fails in 9 of 90 for WIRE-P",
         "98 of 114 failed tanh / sigmoid runs collapse to β ≈ 0 and γ ≈ 0: they fit I(t) and ignore the equations"],
     "3 diseases x 3 noise levels x 10 seeds per activation. The test is done per seed (30 units), not per run (90), because "
     "the same seeds fail at all noise levels. Failed runs collapse to beta and gamma near zero while still fitting I(t).",
     C, fig_w=7.4)

# ═══════════════════════════════════════════════ 13b fairness check (E6)
side("Fairness check: a stronger physics term rescues tanh", P("fig_physics_weight.png"),
     "Grey: physics weight 1 (previous slide).  Blue: physics weight 100.  Bar = % of 90 runs with β more than 50 % wrong.", [
         f"Physics weight 1 → 100: failed runs **WIRE-P {FAILS('E4_inverse', 'WIRE-P')} → {FAILS('E6_inverse_w100', 'WIRE-P')}**,  "
         f"tanh {FAILS('E4_inverse', 'Tanh')} → {FAILS('E6_inverse_w100', 'Tanh')},  "
         f"sigmoid {FAILS('E4_inverse', 'Sigmoid')} → {FAILS('E6_inverse_w100', 'Sigmoid')}",
         f"Median β error of successful runs: WIRE-P {MED_BETA('E4_inverse', 'WIRE-P'):.1f} % → {MED_BETA('E6_inverse_w100', 'WIRE-P'):.1f} %,  "
         f"tanh → {MED_BETA('E6_inverse_w100', 'Tanh'):.1f} %",
         f"Tanh: the collapse came mostly from the weak physics term; WIRE-P vs tanh per seed {SEEDF('E6_inverse_w100', 'WIRE-P')} vs "
         f"{SEEDF('E6_inverse_w100', 'Tanh')} of 30, p = {SEED_P('E6_inverse_w100', 'Tanh'):.2f}: not significant. Sigmoid still fails"],
     "Same 90 settings as the previous slide, only the physics weight changed from 1 to 100. Only three activations were run at "
     "weight 100 (WIRE-P-A and MV-Morlet not), and no activation got its own learning-rate tuning.", C, fig_w=7.4)

# ═══════════════════════════════════════════════ 13 real data
s = slide("Real outbreak: 1978 boarding-school influenza",
          "763 pupils, 14 daily counts; train on days 1 to 10, forecast 11 to 14; beta, sigma, gamma all learned. WIRE-P lands on the "
          "least-squares solution in 9 of 10 seeds (R0 14.2 vs 13.4). tanh and Morlet find another solution (R0 3.9, sigma about 1,000). "
          "R0 is weakly identified: least squares with sigma fixed gives R0 13.4 (fit RMSE 11.9) down to 3.8 (fit RMSE 14.1), "
          "so matching least squares is not proof of the true R0. Pupils 'confined to bed' are not exactly I(t). "
          "SIREN forecasts best but fits worse. The ODE re-integrated with WIRE-P's rates has RMSE fit 14.3, worse than least squares 11.9. "
          "No method forecasts the tail well.", C)
pic(s, P("fig_real_boarding_school.png"), 0.45, 1.55, w=6.9, h=4.95)
caption(s, 0.45, 6.55, 6.9, "Dots: real daily counts.  Lines: model fits and forecast.")
table(s, 7.75, 1.75, [2.1, 1.05, 1.15, 0.8], [
    ["Median of 10 seeds", "RMSE fit", "RMSE fcst", "R₀"],
    ["Least squares", "11.9", "28.6", "13.4"],
    ["WIRE-P", "11.3", "29.0", "14.2"],
    ["Fourier", "11.3", "29.0", "14.2"],
    ["SIREN", "14.2", "18.4", "10.2"],
    ["MV-Morlet", "14.1", "24.2", "3.9"],
    ["tanh", "14.0", "24.6", "3.9"]], size=14, rowh=0.46, hl=2)
bullets(s, 7.75, 5.1, 5.1, 2.1, ["WIRE-P finds the best least-squares fit, but R₀ is weakly identified: R₀ 3.8 fits almost as well (RMSE 14.1 vs 11.9)",
                                  "**Limit:** one small data set; no method forecasts the last 4 days well"], size=15, space=10)

# ═══════════════════════════════════════════════ 14 conclusions
s = slide("Conclusions", "Main evidence is the inverse problem. State the limits before being asked.", D)
cols = [("What we showed", BLUE, ["A PINN finds β, γ and the hidden S, E, R from noisy I(t), σ and starting values given (WIRE-P: β wrong in 3, γ in 9 of 90 runs)",
                                  f"Physics weight 1: the activation decides success, 3 vs 51 – 60 failures of 90 ({SEEDF('E4_inverse', 'WIRE-P')} vs 19 – 22 of 30 seeds)",
                                  f"Physics weight 100: WIRE-P {FAILS('E6_inverse_w100', 'WIRE-P')}, tanh {FAILS('E6_inverse_w100', 'Tanh')}, "
                                  f"sigmoid {FAILS('E6_inverse_w100', 'Sigmoid')} failures of 90 (WIRE-P vs tanh: not significant)",
                                  "Real 1978 data: best least-squares fit, but R₀ weakly identified"]),
        ("Limits", RED, ["WIRE-P is 3 – 8 × slower than tanh (5.7 × on the same CPU)",
                         "Not best on every disease (SARS-2003: 5th of 11)",
                         f"With physics weight 100, tanh also works ({90-FAILS('E6_inverse_w100', 'Tanh')} of 90 runs)",
                         "Least squares is still better on this small, known model",
                         "Weight 100 run for 3 activations only; no per-activation tuning"]),
        ("Next", NAVY, ["Why does a weak physics term let tanh / sigmoid collapse to β, γ → 0?",
                        "More real outbreaks: COVID-19, measles, Ebola",
                        "Same method for DNA-degradation kinetics"])]
for k, (t, col, pts) in enumerate(cols):
    x = 0.65 + k * 4.15
    text(s, x, 1.65, 3.9, 0.5, t, size=22, bold=True, color=col)
    bullets(s, x, 2.4, 3.8, 4.6, pts, size=14, space=10)

# ═══════════════════════════════════════════════ 15 thank you
s = slide("Thank you", "Repository has the slides, code, data instructions and one command per figure.")
text(s, 0.75, 1.6, 7, 0.45, "Reproduce the figures", size=19, bold=True, color=NAVY)
text(s, 0.95, 2.2, 7, 1.3, ["git clone https://" + REPO_URL, "pip install -r requirements.txt", "python reproduce.py numbers", "python reproduce.py figures"],
     size=14, font="Consolas")
bullets(s, 0.75, 3.7, 7.0, 3.0, ["**Code:** PyTorch, float64; one worker script runs all 1,520 jobs",
                                 "**Data:** synthetic SEIR made by the code; 1978 counts are public (BMJ 1978;1:587)",
                                 "**Results:** per-run files; every number on the slides is traceable"], size=15, space=10)
pic(s, F("qr.png"), 9.2, 1.6, w=2.7)
text(s, 8.2, 4.45, 4.7, 0.4, REPO_URL, size=13, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
text(s, 8.2, 5.2, 4.7, 0.8, "Questions?", size=30, bold=True, color=BLUE, align=PP_ALIGN.CENTER)

# ═══════════════════════════════════════════════ backup slides (only if asked)
s = slide("Hyper-parameters (identical for every activation)", "Not tuned per activation. Physics weight: 1 in E4, 100 in E6, 1,000 for the real data.", part="Backup")
table(s, 0.75, 1.6, [2.6, 9.4], [
    ["Item", "Value"],
    ["Network", "1 → 64 → 64 → 64 → 64 → 4, Xavier normal init (SIREN, Fourier: their own), softmax output, IC gate τ₀ = 0.05 (0.02 real data)"],
    ["Collocation", "6,000 curvature-weighted (forward); 2,000 uniform (inverse, real)"],
    ["Phase 1", "Adam 4,000 steps, warm-up 1,000 to 2e-4 then cosine to 8e-6, clip 1.0, λ = 10"],
    ["Phase 2", "Adam 4,000 steps, cosine 8e-6 → 3e-7, clip 0.5, λ: 10 → 1"],
    ["Phase 3", "L-BFGS ≤ 3,000 iterations, history 150, strong Wolfe line search"],
    ["Inverse", "β, γ start at 0.2, 0.1 (R₀ = 2) for every disease; rate learning rate × 50"],
    ["Real data", "physics weight 1,000; β, σ, γ start at 1, 1, 0.5"],
    ["Precision", "float64 throughout; 10 seeds per setting"]], size=14, rowh=0.52, left=2)

s = slide("The WIRE-P activation", "Five trainable parameters per neuron (omega, b, s, p, alpha); the phase phi is tied to alpha and omega, "
          "which makes the shape asymmetric.", "Backup")
text(s, 0.55, 1.55, 12.2, 0.6, "ψ(x) = cos(ωz + φ) · (1 + αz²)⁻ᵖ ,     z = (x − b)/s ,     φ = arctan(αω)",
     size=24, font="Cambria Math", italic=True, color=NAVY, align=PP_ALIGN.CENTER)
pic(s, P("fig_activation_admissibility.png"), 0.55, 2.3, w=12.25, h=3.4)
bullets(s, 0.75, 5.9, 12.0, 1.0, ["Cosine wave inside a slowly decaying envelope; the tied phase φ makes it asymmetric",
                                  "5 trainable parameters per neuron: ω, b, s, p, α"], size=16, space=6)

wide("Ablation: removing the phase φ raises the error", P("fig_phase_pairs.png"),
     "Each line = one seed, same network with and without φ.", [
         "Lower error with the phase in **29 of 30** pairs (1.6 – 2.2 ×)",
         "A zero-mean version (WIRE-P-A) gives a similar error: wavelet admissibility is not what helps"],
     "Paired by seed.", "Backup", fig_h=3.8, size=16)

prs.save(OUT)
print("saved", OUT, len(prs.slides), "slides")
