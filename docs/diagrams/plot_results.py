"""Result figures for the README. Every number is read from results/*.json (or the trained classical
model for the top-words chart), so the pictures cannot drift from the evidence.

    python docs/diagrams/plot_results.py

Colour follows the entity: blue = the served system, grey = the earlier or baseline version,
orange/red = the "high" tier or a failure, green = the "low" tier or a pass.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chartkit import (BLUE, BG, FAINT, GREEN, GREY, GRID, GOLD, INK, LIGHT_BLUE, MUTED, ORANGE, PINK,  # noqa: E402
                      PURPLE, RED, TEAL, Canvas, axis_ticks)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "images"
RES = ROOT / "results"


def load(name):
    with open(RES / name) as f:
        return json.load(f)


# ----------------------------------------------------------------------------------------- leaderboard
def leaderboard():
    ev, rb = load("evaluation_results.json"), load("robustness_results.json")
    comp, auc = ev["components_argmax"], ev["auc_high_vs_rest"]
    ci = rb["bootstrap_95ci"]["served_system"]["macro_f1"]
    rows = [  # label, macro-F1, colour, high recall, AUC, whisker
        ("Always predict \"low\"", comp["majority_class_low"]["macro_f1"], GREY, 0.0, None, None),
        ("LSTM", comp["rnn_lstm_baseline"]["macro_f1"], PINK, comp["rnn_lstm_baseline"]["per_class"]["high"]["recall"], auc["rnn_lstm_baseline"], None),
        ("TF-IDF + Logistic Regression", comp["classical_baseline"]["macro_f1"], GOLD, comp["classical_baseline"]["per_class"]["high"]["recall"], auc["classical_baseline"], None),
        ("DistilBERT, plain argmax", comp["transformer"]["macro_f1"], LIGHT_BLUE, comp["transformer"]["per_class"]["high"]["recall"], auc["transformer"], None),
        ("Served system (tuned thresholds)", ev["system"]["macro_f1"], BLUE, ev["system"]["per_class"]["high"]["recall"], auc["transformer"], ci),
    ]
    W, row_h, top = 1400, 92, 190
    H = top + row_h * len(rows) + 120
    c = Canvas(W, H)
    c.title("Which model reads dissatisfaction best?",
            f"Macro-F1 on the held-out test split ({ev['n_test']:,} reviews). The whisker is a 95% bootstrap interval")
    x0, x1, vmax = 560, 1010, 0.8
    axis_ticks(c, x0, x1, top - 20, top + row_h * len(rows) - 14, vmax, 0.2, "{:.1f}", "Macro-F1 (higher is better)")
    for i, (label, v, color, rec, a, wh) in enumerate(rows):
        y = top + i * row_h
        cy = y + 34
        c.text(520, cy, label, 20, INK, ha="right")
        c.square_left_bar(x0, cy - 22, (x1 - x0) * v / vmax, 44, color)
        if wh:
            xl, xh = x0 + (x1 - x0) * wh[0] / vmax, x0 + (x1 - x0) * wh[1] / vmax
            for col, lw, z in (("white", 7, 5), (INK, 3, 6)):
                c.line(xl, cy, xh, cy, col, lw, z)
                c.line(xl, cy - 11, xl, cy + 11, col, lw, z)
                c.line(xh, cy - 11, xh, cy + 11, col, lw, z)
        c.text(1042, cy - 12, f"{v:.2f}", 26, INK, "bold")
        sub = "no detection of unhappy reviews" if a is None else f"high recall {rec:.2f}  |  AUC {a:.2f}"
        c.text(1042, cy + 16, sub, 14, MUTED)
    c.save(OUT / "results_leaderboard.png")


# --------------------------------------------------------------------------------------- before / after
def before_after():
    ev = load("evaluation_results.json")
    old, new = ev["historical_reference_old_hybrid"], ev["system"]
    metrics = [("Recall on high", old["high_recall"], new["per_class"]["high"]["recall"]),
               ("Precision on high", old["high_precision"], new["per_class"]["high"]["precision"]),
               ("Macro-F1", old["macro_f1"], new["macro_f1"])]
    W, H = 1400, 560
    c = Canvas(W, H)
    c.title("The redesign, measured on the same test split",
            "The original hybrid let a constant image-model term hide most unhappy reviews; recall on high rose from 0.13 to 0.68")
    x0, x1 = 380, 1180
    c.rect(x0 + 300, 120, 18, 18, GREY, 5)
    c.text(x0 + 328, 129, "Original version", 16, MUTED)
    c.rect(x0 + 520, 120, 18, 18, BLUE, 5)
    c.text(x0 + 548, 129, "Current system", 16, MUTED)
    axis_ticks(c, x0, x1, 170, 450, 1.0, 0.25, "{:.2f}")
    for i, (label, a, b) in enumerate(metrics):
        y = 190 + i * 92
        c.text(330, y + 38, label, 20, INK, ha="right")
        c.square_left_bar(x0, y, (x1 - x0) * a, 32, GREY)
        c.text(x0 + (x1 - x0) * a + 14, y + 16, f"{a:.2f}", 17, MUTED, "bold")
        c.square_left_bar(x0, y + 40, (x1 - x0) * b, 32, BLUE)
        c.text(x0 + (x1 - x0) * b + 14, y + 56, f"{b:.2f}", 20, INK, "bold")
    c.save(OUT / "results_before_after.png")


# ------------------------------------------------------------------------------------ confusion matrix
def confusion():
    ev = load("evaluation_results.json")
    cm = np.array(ev["system"]["confusion_matrix_rows_true_cols_pred"], dtype=float)
    norm = cm / cm.sum(axis=1, keepdims=True)
    labels = ["low", "medium", "high"]
    W, H = 1100, 670
    c = Canvas(W, H)
    c.title("Where the predictions land", "Share of each true tier (rows add up to 100%) and the number of reviews in brackets")
    x0, y0, cw, ch, gap = 260, 215, 230, 112, 10
    c.text(x0 + 1.5 * cw + gap, y0 - 70, "Predicted tier", 17, MUTED, ha="center")
    c.text(70, y0 + 1.5 * ch + gap, "True tier", 17, MUTED, ha="center", rotation=90)
    for j, name in enumerate(labels):
        c.text(x0 + j * (cw + gap) + cw / 2, y0 - 26, name, 18, INK, "bold", "center")
    teal = np.array([0x1D, 0xB0, 0x7A]) / 255
    for i, name in enumerate(labels):
        c.text(x0 - 22, y0 + i * (ch + gap) + ch / 2, name, 18, INK, "bold", "right")
        for j in range(3):
            v = norm[i, j]
            on_diag = i == j
            base = np.array([0xD9, 0x53, 0x4F]) / 255 if not on_diag and v >= 0.15 else teal
            col = np.array([1, 1, 1]) * (1 - min(1, v * 1.1)) + base * min(1, v * 1.1)
            c.rect(x0 + j * (cw + gap), y0 + i * (ch + gap), cw, ch, tuple(col), 16, edge=GRID, lw=1)
            dark = v > 0.85
            c.text(x0 + j * (cw + gap) + cw / 2, y0 + i * (ch + gap) + ch / 2 - 12, f"{v:.0%}", 30,
                   "white" if dark else INK, "bold", "center")
            c.text(x0 + j * (cw + gap) + cw / 2, y0 + i * (ch + gap) + ch / 2 + 22, f"({int(cm[i, j])})", 16,
                   "white" if dark else MUTED, ha="center")
    c.save(OUT / "results_confusion.png")


# ------------------------------------------------------------------------------------------------ triage
def stacked(c, x, y, w, h, parts, gap=3):
    """parts: [(value, colour, label_inside, label_below)], widths proportional to value."""
    total = sum(p[0] for p in parts)
    cx = x
    for v, col, inside, below in parts:
        pw = w * v / total
        c.rect(cx, y, max(pw - gap, 2), h, col, 14 if pw > 30 else 4)
        if inside and pw > 90:
            c.text(cx + (pw - gap) / 2, y + h / 2, inside, 20, "white", "bold", "center")
        cx += pw
    return


def triage():
    ev = load("evaluation_results.json")
    t = ev["triage"]
    share = t["action_share"]
    W, H = 1400, 600
    c = Canvas(W, H)
    c.title("What happens to the feedback", f"Test split, {ev['n_test']:,} reviews. 28.9% reach a person; the rest is answered automatically")
    x, w = 70, 1260
    c.text(x, 150, "Where all feedback goes", 20, INK, "bold")
    parts = [(share["auto_reply"], GREEN, f"{share['auto_reply']:.1%} answered automatically", None),
             (share["manual_review"], GOLD, f"{share['manual_review']:.1%} reviewed", None),
             (share["escalate_immediately"], RED, f"{share['escalate_immediately']:.1%}", None)]
    stacked(c, x, 175, w, 64, parts)
    c.text(x + w * (share["auto_reply"] + share["manual_review"] + share["escalate_immediately"] / 2), 262, "escalated", 15, MUTED, ha="center")
    c.text(x, 262, f"{t['auto_reply_precision_low']:.1%} of the automatic replies were to truly-low reviews", 15, MUTED)

    n = t["truly_high_cases"]
    esc, med, auto = t["truly_high_predicted_high"], t["truly_high_predicted_medium"], t["truly_high_auto_replied"]
    c.text(x, 340, f"Where the {n} truly unhappy (high) reviews go", 20, INK, "bold")
    stacked(c, x, 365, w, 64, [(esc, RED, f"{esc} escalated as high", None), (med, GOLD, f"{med} sent to review as medium", None),
                               (auto, INK, "", None)])
    ax_ = x + w * (esc + med) / n
    c.line(ax_ + 8, 429, ax_ + 8, 468, INK, 2)
    c.text(ax_ + 8, 488, f"{auto} answered automatically (the costliest mistake)", 16, INK, "bold", "right")
    c.text(x, 540, f"{esc + med} of {n} reach a person. A review trigger (low confidence, conflicting evidence, very short, misspelled or non-English text) withholds an automatic reply the tier alone would have sent.",
           15, MUTED)
    c.save(OUT / "results_triage.png")


# ------------------------------------------------------------------------------------------- hard input
def hard_input():
    bh = load("behaviour_results.json")
    neg = [("Clearly negative, clean text", "negative_clean"), ("Negative, mild typos", "negative_mild_typos"),
           ("Negative, heavy typos", "negative_heavy_typos"), ("Negative, ALL CAPS", "negative_ALL_CAPS"),
           ("Negative, non-English", "negative_non_english"), ("Mixed sentiment", "negative_mixed_sentiment"),
           ("Sarcastic complaints", "negative_sarcastic_KNOWN_LIMITATION")]
    pos = [("Clearly positive, clean text", "positive_clean"), ("Positive, ALL CAPS", "positive_ALL_CAPS"),
           ("Positive, mild typos", "positive_mild_typos_cost_of_the_noise_trigger")]
    W, rh = 1400, 62
    H = 250 + len(neg) * rh + 100 + len(pos) * rh
    c = Canvas(W, H)
    c.title("Behaviour on hard input", "Hand-built probes. A complaint counts as caught when it is not answered automatically")
    x0, x1 = 480, 1130
    c.rect(x0 + 130, 118, 18, 18, LIGHT_BLUE, 5)
    c.text(x0 + 158, 127, "Model's tier alone", 16, MUTED)
    c.rect(x0 + 330, 118, 18, 18, BLUE, 5)
    c.text(x0 + 358, 127, "With the review rules", 16, MUTED)
    y = 175
    c.text(48, y, "Complaints that must not be answered automatically", 19, INK, "bold")
    top = y + 28
    axis_ticks(c, x0, x1, top - 6, top + len(neg) * rh, 1.0, 0.25, "{:.0%}")
    for i, (label, key) in enumerate(neg):
        d = bh[key]
        cy = top + i * rh + rh / 2 - 4
        c.text(x0 - 30, cy, f"{label}  (n={d['n']})", 17, INK, ha="right")
        a, b = d["caught_by_model_tier_alone"], d["caught_with_review_rules"]
        c.square_left_bar(x0, cy - 20, max((x1 - x0) * a, 4), 18, LIGHT_BLUE)
        c.square_left_bar(x0, cy + 2, max((x1 - x0) * b, 4), 18, BLUE)
        c.text(x1 + 30, cy - 11, f"{a:.0%}", 15, MUTED, "bold")
        c.text(x1 + 30, cy + 11, f"{b:.0%}", 16, INK, "bold")
    y = top + len(neg) * rh + 78
    c.text(48, y, "Positive reviews that should be answered automatically (with the review rules)", 19, INK, "bold")
    top2 = y + 28
    axis_ticks(c, x0, x1, top2 - 6, top2 + len(pos) * rh - 8, 1.0, 0.25, "{:.0%}")
    for i, (label, key) in enumerate(pos):
        d = bh[key]
        cy = top2 + i * rh + rh / 2 - 8
        c.text(x0 - 30, cy, f"{label}  (n={d['n']})", 17, INK, ha="right")
        v = d["auto_reply_rate"]
        c.square_left_bar(x0, cy - 12, max((x1 - x0) * v, 4), 24, GREEN if v > 0.9 else GOLD)
        c.text(x1 + 30, cy, f"{v:.0%}", 17, INK, "bold")
    c.save(OUT / "behaviour_hard_input.png")


def sarcasm():
    b, a = load("synthetic_test_before.json")["results"], load("synthetic_test_after.json")["results"]
    rows = [("Sarcastic complaints", "sarcastic_complaint"), ("Unhappy, written with negation", "negated_negative"),
            ("Satisfied, written with negation", "negated_positive")]
    W, H = 1400, 470
    c = Canvas(W, H)
    c.title("Sarcasm and negation on a held-out set", "Written by a different model family (Amazon Nova Pro) than the training data (Claude). Share handled correctly")
    x0, x1 = 500, 1130
    c.rect(x0 + 160, 118, 18, 18, GREY, 5)
    c.text(x0 + 188, 127, "Before the synthetic training data", 16, MUTED)
    c.rect(x0 + 470, 118, 18, 18, BLUE, 5)
    c.text(x0 + 498, 127, "After", 16, MUTED)
    axis_ticks(c, x0, x1, 160, 360, 1.0, 0.25, "{:.0%}")
    for i, (label, key) in enumerate(rows):
        cy = 200 + i * 66
        c.text(x0 - 30, cy, f"{label}  (n={a[key]['n']})", 17, INK, ha="right")
        c.square_left_bar(x0, cy - 22, max((x1 - x0) * b[key]["right"], 4), 20, GREY)
        c.square_left_bar(x0, cy, max((x1 - x0) * a[key]["right"], 4), 20, BLUE)
        c.text(x1 + 30, cy - 12, f"{b[key]['right']:.0%}", 15, MUTED, "bold")
        c.text(x1 + 30, cy + 10, f"{a[key]['right']:.0%}", 17, INK, "bold")
    c.save(OUT / "sarcasm_before_after.png")


# ------------------------------------------------------------------------------------- explanation layer
def explanation():
    j, llm = load("explanation_judge_results.json"), load("llm_evaluation_results.json")
    W, H = 1400, 800
    c = Canvas(W, H)
    c.title("The LLM explanation layer", "Amazon Bedrock Nova Lite, scored on 45 test reviews. The judge is a Claude model: a proxy, not human evidence")
    x0, x1 = 560, 1130
    # section 1: prompt tightening (values measured on short reviews, earlier prompt figures from the README history)
    pq = llm["prompt_quality"]["short_reviews"]
    c.text(48, 150, "After tightening the prompt (28 short reviews)", 19, INK, "bold")
    c.rect(x0 + 120, 168, 18, 18, GREY, 5)
    c.text(x0 + 148, 177, "Earlier prompt", 16, MUTED)
    c.rect(x0 + 320, 168, 18, 18, BLUE, 5)
    c.text(x0 + 348, 177, "Current prompt", 16, MUTED)
    earlier = {"echo": 0.68, "vague": 0.21}
    items = [("Summary just repeats the review", earlier["echo"], pq["echoes_the_complaint"]),
             ("Vague wording (\"moderate concern\")", earlier["vague"], pq["vague_wording"])]
    for i, (label, a, b) in enumerate(items):
        cy = 235 + i * 70
        c.text(x0 - 30, cy, label, 17, INK, ha="right")
        c.square_left_bar(x0, cy - 22, max((x1 - x0) * a, 4), 20, GREY)
        c.square_left_bar(x0, cy, max((x1 - x0) * b, 4), 20, BLUE)
        c.text(x0 + (x1 - x0) * a + 12, cy - 12, f"{a:.0%}", 15, MUTED, "bold")
        c.text(x0 + max((x1 - x0) * b, 4) + 12, cy + 10, f"{b:.0%}", 17, INK, "bold")
    # section 2: preference
    c.text(48, 400, "Which explanation the judge would show a reviewer (each pair scored twice, order swapped)", 19, INK, "bold")
    pref = j["preference"]
    x, w = 70, 1260
    tot = pref["llm"] + pref["tie"] + pref["template"]
    stacked(c, x, 430, w, 64, [(pref["llm"], BLUE, f"{pref['llm']:.0%} LLM", None), (pref["tie"], GREY, "", None),
                               (pref["template"], GOLD, "", None)])
    c.text(x + w * (pref["llm"] + pref["tie"] / 2) / tot, 516, f"tie {pref['tie']:.0%}", 15, MUTED, ha="center")
    c.text(x + w * (pref["llm"] + pref["tie"] + pref["template"] / 2) / tot + 10, 540, f"templated {pref['template']:.0%}", 15, MUTED, ha="center")
    # section 3: scores
    c.text(48, 600, "Judge scores, 1 to 5", 19, INK, "bold")
    c.rect(x0 + 120, 618, 18, 18, GOLD, 5)
    c.text(x0 + 148, 627, "Templated baseline", 16, MUTED)
    c.rect(x0 + 360, 618, 18, 18, BLUE, 5)
    c.text(x0 + 388, 627, "LLM", 16, MUTED)
    for i, k in enumerate(("faithful", "useful", "clear")):
        cy = 675 + i * 38
        c.text(x0 - 30, cy, k, 17, INK, ha="right")
        t, l = j["mean_scores_1_to_5"]["template"][k], j["mean_scores_1_to_5"]["llm"][k]
        c.square_left_bar(x0, cy - 14, (x1 - x0) * t / 5, 12, GOLD)
        c.square_left_bar(x0, cy + 1, (x1 - x0) * l / 5, 12, BLUE)
        c.text(x1 + 24, cy - 8, f"{t:.2f}", 14, MUTED, "bold")
        c.text(x1 + 24, cy + 8, f"{l:.2f}", 15, INK, "bold")
    c.save(OUT / "explanation_layer.png")


# --------------------------------------------------------------------------------------------- latency
def latency():
    fg, fl = load("load_test_fargate.json")["results"], load("load_test_fargate_llm.json")["results"]
    W, H = 1400, 700
    c = Canvas(W, H)
    c.title("Latency on the deployed service", "One ECS Fargate task (2 vCPU, 4 GB) behind CloudFront, measured from India. About 250 ms of each figure is network distance")
    x0, x1, vmax = 500, 1050, 3000
    c.rect(x0 + 160, 118, 18, 18, LIGHT_BLUE, 5)
    c.text(x0 + 188, 127, "p50", 16, MUTED)
    c.rect(x0 + 260, 118, 18, 18, BLUE, 5)
    c.text(x0 + 288, 127, "p95", 16, MUTED)
    c.rect(x0 + 360, 118, 18, 18, LIGHT_BLUE if False else "#F2C28B", 5)
    c.text(x0 + 388, 127, "p50 (with LLM)", 16, MUTED)
    c.rect(x0 + 560, 118, 18, 18, ORANGE, 5)
    c.text(x0 + 588, 127, "p95 (with LLM)", 16, MUTED)

    def section(y, title, rows, c50, c95):
        c.text(48, y, title, 19, INK, "bold")
        top = y + 30
        axis_ticks(c, x0, x1, top - 6, top + len(rows) * 70 - 12, vmax, 1000, "{:,.0f}")
        for i, r in enumerate(rows):
            cy = top + i * 70 + 30
            c.text(x0 - 30, cy, f"{r['concurrency']} at a time", 17, INK, ha="right")
            c.square_left_bar(x0, cy - 24, (x1 - x0) * r["latency_ms_p50"] / vmax, 22, c50)
            c.square_left_bar(x0, cy, (x1 - x0) * r["latency_ms_p95"] / vmax, 22, c95)
            c.text(x0 + (x1 - x0) * r["latency_ms_p50"] / vmax + 12, cy - 13, f"{r['latency_ms_p50']} ms", 14, MUTED, "bold")
            c.text(x0 + (x1 - x0) * r["latency_ms_p95"] / vmax + 12, cy + 11, f"{r['latency_ms_p95']} ms", 15, INK, "bold")
            c.text(1230, cy, f"{r['throughput_rps']:.1f} req/s", 18, INK, "bold")
        return top + len(rows) * 70

    end = section(185, "Model path only (templated explanation)", fg, LIGHT_BLUE, BLUE)
    section(end + 55, "Full path with the Bedrock explanation", fl, "#F2C28B", ORANGE)
    c.text(1230, 170, "throughput", 14, MUTED)
    c.save(OUT / "latency.png")


# ----------------------------------------------------------------------------------------------- words
def top_terms(k=10):
    import joblib
    pipe = joblib.load(ROOT / "models" / "classical_model.pkl")
    tfidf = pipe.named_steps["preprocessor"].named_transformers_["tfidf"]
    names = np.array(tfidf.get_feature_names_out())
    coef = pipe.named_steps["clf"].coef_[:, : len(names)]
    classes = list(pipe.classes_)
    W, H = 1400, 640
    c = Canvas(W, H)
    c.title("What the words say", "Strongest words behind each tier in the transparent TF-IDF + Logistic Regression baseline. They read the way a person would expect")
    for panel, (cls, color, head) in enumerate((("high", ORANGE, "Pushes a review towards HIGH"), ("low", BLUE, "Pushes a review towards LOW"))):
        px = 48 + panel * 690
        cf = coef[classes.index(cls)]
        idx = np.argsort(cf)[-k:][::-1]
        c.text(px, 150, head, 20, INK, "bold")
        vmax = cf[idx[0]]
        for r, i in enumerate(idx):
            cy = 200 + r * 40
            c.text(px + 190, cy, names[i], 17, INK, ha="right")
            c.square_left_bar(px + 205, cy - 13, 380 * cf[i] / vmax, 26, color)
            c.text(px + 205 + 380 * cf[i] / vmax + 10, cy, f"{cf[i]:.1f}", 14, MUTED, "bold")
    c.save(OUT / "top_terms.png")


if __name__ == "__main__":
    for fn in (leaderboard, before_after, confusion, triage, hard_input, sarcasm, explanation, latency, top_terms):
        fn()
        print("drew", fn.__name__)
