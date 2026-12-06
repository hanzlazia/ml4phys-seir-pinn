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
         "Goal: find **β, γ** and the hidden **S, E, R** from I(t) alone"],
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
         "Slow and fast epidemics with the same network and the same training"],
     "Forward problem: beta, sigma, gamma known, the network learns S, E, I, R from the equations. Median relative L2 error over "
     "ten seeds.", B, fig_h=3.4)

# ═══════════════════════════════════════════════ 7b inverse architecture
side("Inverse problem: only I(t) is given, β and γ are learned", P("model_architecture_inverse.png"),
     "Same network. Red dots: the only data.  Red box i(τ): the only output compared with data.", [
         "Data: only I(t), one point every 2 days, with 0, 5 or 10 % noise; S, E, R never given",
         "β, γ unknown: two extra trainable numbers, start at **0.2 and 0.1** (not the truth)",
         "Data loss: only i(t) vs the dots;  physics loss: all four SEIR equations with the current β, γ",
         "One optimiser updates the weights **and** β, γ; after training read β, γ and S, E, R"],
     "Only the correct beta and gamma let the network both fit I(t) and satisfy the equations, so training finds them. "
     "sigma and the starting values are known. 2,000 uniform collocation points.", B, fig_w=8.0, size=16)

# ═══════════════════════════════════════════════ 8 inverse result
wide("Result: from I(t) alone, the PINN finds β and the hidden S, R", P("fig_inverse_reconstruction.png"),
     "Only the middle curve is given to the network.  Black: truth.  Blue: WIRE-P.  Grey dotted: tanh.", [
         "WIRE-P: β error **3.9 %**, hidden S(t) and R(t) on the true curve",
         "Over all runs: median β error **2.5 %** (clean data), **12 %** (10 % noise)",
         "But tanh fits I(t) just as well and still gets β completely wrong → **does the activation matter?**"],
     "COVID-19, 5 percent noise, seed 7. The tanh run is the bridge to part 3: it fits the data perfectly but beta goes to zero.",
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
    ["", "**total**", "**1,250**"]], size=15, rowh=0.47, left=2)

# ═══════════════════════════════════════════════ 10 forward comparison
wide("Forward problem: WIRE-P has the lowest error on 2 of 3 diseases", P("fig_forest_ratio.png"),
     "Each dot = error of WIRE-P ÷ error of another activation.  Left of 1 = WIRE-P is better.", [
         "Blue: WIRE-P clearly better,  grey: no real difference,  red: WIRE-P worse",
         "Hantavirus and COVID-19: about **1.7 ×** lower error than tanh",
         "SARS-2003: sigmoid is better. A small gain, not the main result"],
     "Error ratio with a 95 percent bootstrap interval over ten seeds.", C, fig_h=3.7, size=16)

# ═══════════════════════════════════════════════ 11 training loss
wide("Training loss: WIRE-P reaches a lower final loss", P("fig_loss_wirep_morlet.png"),
     "Blue: WIRE-P,  orange: MV-Morlet (mean ± 1σ of 10 seeds).  Grey line: Adam phase 2.  Red line: L-BFGS starts.", [
         "During Adam, MV-Morlet is lower and noisier; WIRE-P falls more smoothly",
         "After L-BFGS starts, WIRE-P drops further and ends **lower on all three diseases** (lower in 24 of 30 paired runs)",
         "A low loss alone is not enough: the next slide shows what really separates them"],
     "Total training loss of the forward problem, mean across seeds with one standard deviation shaded.", C, fig_h=3.65, size=16)

# ═══════════════════════════════════════════════ 12 inverse comparison
side("Inverse problem: the activation decides success", P("fig_failure_rate.png"),
     "Bar = % of runs where β ended more than 50 % wrong.", [
         "Failed runs out of 90:\n**WIRE-P 3**,  MV-Morlet 51,  tanh 54,  sigmoid 60",
         "Others fail even with clean data (blue bars): not a noise problem",
         "Fisher exact test: p < 10⁻¹⁵ for each pair"],
     "3 diseases x 3 noise levels x 10 seeds per activation. Failed tanh runs collapse to beta near zero while still fitting I(t).",
     C, fig_w=7.4)

# ═══════════════════════════════════════════════ 13 real data
s = slide("Real outbreak: 1978 boarding-school influenza",
          "763 pupils, 14 daily counts; train on days 1 to 10, forecast 11 to 14; beta, sigma, gamma all learned. WIRE-P lands on the "
          "least-squares solution (R0 about 13). tanh and Morlet find another solution (R0 3.9). No method forecasts the tail well.", C)
pic(s, P("fig_real_boarding_school.png"), 0.45, 1.55, w=6.9, h=4.95)
caption(s, 0.45, 6.55, 6.9, "Dots: real daily counts.  Lines: model fits and forecast.")
table(s, 7.75, 1.75, [2.1, 1.05, 1.15, 0.8], [
    ["Median of 10 seeds", "RMSE fit", "RMSE fcst", "R₀"],
    ["Least squares", "11.9", "28.6", "13.4"],
    ["WIRE-P", "11.6", "28.6", "13.2"],
    ["MV-Morlet", "14.1", "24.2", "3.9"],
    ["tanh", "14.0", "24.5", "3.9"]], size=14, rowh=0.46, hl=2)
bullets(s, 7.75, 4.45, 5.1, 2.5, ["WIRE-P finds the same answer as least squares (R₀ ≈ 13)",
                                  "**Limit:** one small data set; no method forecasts the last 4 days well"], size=15, space=10)

# ═══════════════════════════════════════════════ 14 conclusions
s = slide("Conclusions", "Main evidence is the inverse problem. State the limits before being asked.", D)
cols = [("What we showed", BLUE, ["A PINN finds β, γ and the hidden S, E, R from noisy I(t) alone",
                                  "With the same network, the activation decides success: 3 vs 51 – 60 failures of 90",
                                  "WIRE-P matches least squares on real 1978 data"]),
        ("Limits", RED, ["WIRE-P is 3.3 × slower to train than tanh",
                         "Not best on every disease (SARS: sigmoid)",
                         "Least squares is still better on this small, known model"]),
        ("Next", NAVY, ["Why do tanh / sigmoid collapse to β → 0?",
                        "More real outbreaks: COVID-19, measles, Ebola",
                        "Same method for DNA-degradation kinetics"])]
for k, (t, col, pts) in enumerate(cols):
    x = 0.65 + k * 4.15
    text(s, x, 1.65, 3.9, 0.5, t, size=22, bold=True, color=col)
    bullets(s, x, 2.4, 3.8, 4.4, pts, size=16, space=16)

# ═══════════════════════════════════════════════ 15 thank you
s = slide("Thank you", "Repository has the slides, code, data instructions and one command per figure.")
text(s, 0.75, 1.6, 7, 0.45, "Reproduce the figures", size=19, bold=True, color=NAVY)
text(s, 0.95, 2.2, 7, 1.3, ["git clone https://" + REPO_URL, "pip install -r requirements.txt", "python build/reproduce_key_figure.py"],
     size=14, font="Consolas")
bullets(s, 0.75, 3.7, 7.0, 3.0, ["**Code:** PyTorch, float64; one worker script runs all 1,250 jobs",
                                 "**Data:** synthetic SEIR made by the code; 1978 counts are public (BMJ 1978;1:587)",
                                 "**Results:** per-run files; every number on the slides is traceable"], size=15, space=10)
pic(s, F("qr.png"), 9.2, 1.6, w=2.7)
text(s, 8.2, 4.45, 4.7, 0.4, REPO_URL, size=13, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
text(s, 8.2, 5.2, 4.7, 0.8, "Questions?", size=30, bold=True, color=BLUE, align=PP_ALIGN.CENTER)

# ═══════════════════════════════════════════════ backup slides (only if asked)
s = slide("Hyper-parameters (identical for every activation)", part="Backup")
table(s, 0.75, 1.6, [2.6, 9.4], [
    ["Item", "Value"],
    ["Network", "1 → 64 → 64 → 64 → 64 → 4, Xavier normal init, softmax output, IC gate τ₀ = 0.05"],
    ["Collocation", "6,000 curvature-weighted (forward); 2,000 uniform (inverse, real)"],
    ["Phase 1", "Adam 4,000 steps, warm-up 1,000 to 2e-4 then cosine to 8e-6, clip 1.0, λ = 10"],
    ["Phase 2", "Adam 4,000 steps, cosine 8e-6 → 3e-7, clip 0.5, λ: 10 → 1"],
    ["Phase 3", "L-BFGS ≤ 3,000 iterations, history 150, strong Wolfe line search"],
    ["Inverse", "β, γ start at 0.2, 0.1 (R₀ = 2) for every disease; rate learning rate × 50"],
    ["Real data", "physics weight 1,000; β, σ, γ start at 1, 1, 0.5"],
    ["Precision", "float64 throughout; 10 seeds per setting"]], size=14, rowh=0.52, left=2)

s = slide("The WIRE-P activation", "Five trainable parameters per neuron; in training they move less than 5 percent, so the fixed "
          "asymmetric shape does the work.", "Backup")
text(s, 0.55, 1.55, 12.2, 0.6, "ψ(x) = cos(ωz + φ) · (1 + αz²)⁻ᵖ ,     z = (x − b)/s ,     φ = arctan(αω)",
     size=24, font="Cambria Math", italic=True, color=NAVY, align=PP_ALIGN.CENTER)
pic(s, P("fig_activation_admissibility.png"), 0.55, 2.3, w=12.25, h=3.4)
bullets(s, 0.75, 5.9, 12.0, 1.0, ["Cosine wave inside a slowly decaying envelope; the tied phase φ makes it asymmetric",
                                  "5 trainable parameters per neuron; they move < 5 % in training"], size=16, space=6)

wide("Ablation: removing the phase φ raises the error", P("fig_phase_pairs.png"),
     "Each line = one seed, same network with and without φ.", [
         "Lower error with the phase in **29 of 30** pairs (1.6 – 2.3 ×)",
         "A zero-mean version gives the same error: the asymmetric shape helps, not wavelet theory"],
     "Paired by seed.", "Backup", fig_h=3.8, size=16)

prs.save(OUT)
print("saved", OUT, len(prs.slides), "slides")
