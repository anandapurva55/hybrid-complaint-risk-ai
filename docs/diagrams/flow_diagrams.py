"""Draws docs/images/request-flow.svg (what happens on one request) and docs/images/decision-flow.svg
(how the decision and the review rules work). Plain SVG written by hand, no third-party library.

    python docs/diagrams/flow_diagrams.py

Numbers shown here (0.45, 0.25, 0.30, 4 words) mirror models/decision_config.json and src/hybrid_risk/decision.py.
"""
from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "images"
SANS = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
INK, MUTED, LINE, BG = "#1F2A44", "#5B6478", "#D0D7DE", "#FFFFFF"
# (fill, stroke) pairs
C = {"grey": ("#F3F4F6", "#6B7280"), "purple": ("#F3EEFF", "#8250DF"), "blue": ("#E8F0FE", "#2B78D6"),
     "orange": ("#FFF4E8", "#E5862B"), "green": ("#E6F6EE", "#1DB07A"), "pink": ("#FDEBF3", "#D6407F"),
     "red": ("#FDECEA", "#D9534F"), "amber": ("#FFF6DD", "#C98A00")}


class Svg:
    def __init__(self, w, h, label):
        self.w, self.h, self.parts = w, h, []
        self.label = label
        self.markers = {}

    def marker(self, color):
        key = color.lstrip("#")
        self.markers[key] = (f'<marker id="a{key}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" '
                             f'orient="auto-start-reverse"><path d="M0 1 L10 5 L0 9 z" fill="{color}"/></marker>')
        return f"url(#a{key})"

    def add(self, s):
        self.parts.append(s)

    def rect(self, x, y, w, h, fill, stroke, rx=12, sw=1.6, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>')

    def text(self, x, y, s, size=13, weight="400", fill=INK, anchor="start", family=SANS, halo=False):
        h = ' paint-order="stroke" stroke="#fff" stroke-width="5" stroke-linejoin="round"' if halo else ""
        self.add(f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
                 f'text-anchor="{anchor}"{h}>{escape(s)}</text>')

    def line(self, x1, y1, x2, y2, color=LINE, sw=1.6, dash=None, arrow=False):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        m = f' marker-end="{self.marker(color)}"' if arrow else ""
        self.add(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{sw}"{d}{m}/>')

    def path(self, d, color, sw=1.8, dash=None, arrow=False):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        m = f' marker-end="{self.marker(color)}"' if arrow else ""
        self.add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}"{da}{m} stroke-linejoin="round"/>')

    def chip(self, cx, cy, s, color, r=11):
        self.add(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{color}" stroke="#fff" stroke-width="2"/>')
        self.text(cx, cy + 4, s, 11.5 if len(s) < 3 else 9.5, "700", "#fff", "middle")

    def save(self, name):
        defs = "<defs>" + "".join(self.markers.values()) + "</defs>"
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}" '
               f'role="img" aria-label="{escape(self.label)}">{defs}'
               f'<rect x="0.75" y="0.75" width="{self.w - 1.5}" height="{self.h - 1.5}" rx="14" fill="{BG}" stroke="{LINE}" stroke-width="1.5"/>'
               + "".join(self.parts) + "</svg>")
        (OUT / name).write_text(svg)
        print("wrote", OUT / name)


# ------------------------------------------------------------------------------------------ request flow
def request_flow():
    actors = [("API client", "caller", "grey", 105), ("CloudFront + WAF", "edge", "purple", 295),
              ("FastAPI service", "ECS Fargate task", "blue", 520), ("DistilBERT", "fine-tuned, int8", "orange", 740),
              ("Decision layer", "pure NumPy rules", "green", 925), ("LLM", "Bedrock, Nova Lite", "pink", 1100)]
    x = {a[0]: a[3] for a in actors}
    colour = {a[0]: C[a[2]][1] for a in actors}
    W, H = 1210, 905
    s = Svg(W, H, "What happens on one request: client, CloudFront and WAF, FastAPI service, DistilBERT, decision layer, LLM")
    s.text(32, 40, "What happens on one request", 21, "700")
    top = 64
    for name, sub, c, cx in actors:
        s.line(cx, top + 58, cx, H - 110, C[c][1], 1.3, "4 6")
        s.rect(cx - 80, top, 160, 54, C[c][0], C[c][1], 12, 1.8)
        s.text(cx, top + 24, name, 14.5, "700", INK, "middle")
        s.text(cx, top + 42, sub, 11.5, "400", MUTED, "middle")

    ys = [175 + i * 62 for i in range(11)]

    def step(i, src, dst, label, dashed=False, num=None):
        y = ys[i]
        a, b = x[src], x[dst]
        d = 1 if b > a else -1
        s.line(a + d * 14, y, b, y, INK, 2, "6 5" if dashed else None, True)
        mid = (a + b) / 2
        s.text(mid + d * 6, y - 12, label, 13, "500", INK, "middle", halo=True)
        s.chip(a, y, str(num or i + 1), colour[src])

    def loop(i, who, label, color=INK, chip=None):
        y, a = ys[i], x[who]
        s.path(f"M{a + 14} {y} h42 v26 h-42", color, 2, None, True)
        s.text(a + 66, y + 18, label, 13, "500", color, "start", halo=True)
        s.chip(a, y, chip or str(i + 1), colour[who] if color == INK else color)

    step(0, "API client", "CloudFront + WAF", "POST /predict with X-API-Key (HTTPS)")
    step(1, "CloudFront + WAF", "FastAPI service", "forward, rate limit per IP applied")
    loop(2, "FastAPI service", "check the API key, validate the fields (422 if invalid)")
    step(3, "FastAPI service", "DistilBERT", "review text")
    step(4, "DistilBERT", "FastAPI service", "class probabilities", True)
    step(5, "FastAPI service", "Decision layer", "calibrate, thresholds, triggers")
    step(6, "Decision layer", "FastAPI service", "tier, action, human_review_required, reasons", True)
    step(7, "FastAPI service", "LLM", "complaint text (sanitised, as data) + the decision (read-only)")
    step(8, "LLM", "FastAPI service", "valid answer: summary, reason, notes", True)
    # failure path
    y = ys[9]
    s.rect(x["FastAPI service"] - 108, y - 22, 700, 58, "#FFFAEB", C["amber"][1], 10, 1.2, "5 4")
    s.text(x["FastAPI service"] - 96, y - 6, "else", 12, "700", C["amber"][1])
    loop(9, "FastAPI service", "empty, contradictory, invented numbers or provider down: retry once, then a local fallback", C["amber"][1], "!")
    step(10, "FastAPI service", "API client", "decision + explanation + explanation_source", True, 10)
    # footer
    fy = H - 92
    s.rect(32, fy, W - 64, 56, "#E6F6EE", C["green"][1], 12, 1.6)
    s.text(W / 2, fy + 24, "Whatever the LLM writes, recommended_action and human_review_required are always", 14, "600", INK, "middle")
    s.text(W / 2, fy + 43, "re-imposed from the decision layer. The LLM can describe the decision, never change it.", 14, "600", INK, "middle")
    s.save("request-flow.svg")


# ----------------------------------------------------------------------------------------- decision flow
def decision_flow():
    W, H = 1040, 820
    s = Svg(W, H, "How the decision and the review rules work: thresholds on calibrated probabilities, then review triggers")
    s.text(32, 40, "How the decision and the review rules work", 21, "700")
    cx = 440

    def node(x, y, w, h, color, title, sub=None):
        s.rect(x, y, w, h, C[color][0], C[color][1], 14, 1.8)
        if sub:
            s.text(x + w / 2, y + h / 2 - 3, title, 14.5, "700", INK, "middle")
            s.text(x + w / 2, y + h / 2 + 17, sub, 12.5, "400", MUTED, "middle")
        else:
            s.text(x + w / 2, y + h / 2 + 5, title, 14.5, "700", INK, "middle")

    def diamond(cy, lines, color="grey", hw=170, hh=52):
        pts = f"{cx},{cy - hh} {cx + hw},{cy} {cx},{cy + hh} {cx - hw},{cy}"
        s.add(f'<polygon points="{pts}" fill="{C[color][0]}" stroke="{C[color][1]}" stroke-width="1.8"/>')
        n = len(lines)
        for i, l in enumerate(lines):
            s.text(cx, cy + 5 + (i - (n - 1) / 2) * 18, l, 13.5, "600", INK, "middle", MONO if "=" in l or "P(" in l else SANS)

    def yes_no(x1, y1, x2, y2, label, dx=0, dy=-8):
        s.line(x1, y1, x2, y2, INK, 2, None, True)
        s.text((x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy, label, 12.5, "700", C["grey"][1], "middle", halo=True)

    # spine
    node(cx - 170, 70, 340, 66, "blue", "Calibrated probabilities", "P(low)   P(medium)   P(high)")
    s.line(cx, 136, cx, 176, INK, 2, None, True)
    d1, d2, d3 = 228, 380, 600
    diamond(d1, ["P(high) at or above", "t_high = 0.45 ?"])
    yes_no(cx + 170, d1, 700, d1, "yes", 0, -9)
    node(700, d1 - 36, 300, 72, "red", "tier: high", "escalate_immediately + human review")

    yes_no(cx, d1 + 52, cx, d2 - 52, "no", 16, 4)
    diamond(d2, ["P(high) + P(medium) at or", "above t_medium = 0.25 ?"])
    yes_no(cx + 170, d2, 700, d2, "yes", 0, -9)
    node(700, d2 - 36, 300, 72, "amber", "tier: medium", "manual_review + human review")

    yes_no(cx, d2 + 52, cx, 470, "no", 16, 2)
    node(cx - 90, 470, 180, 46, "green", "tier: low")
    s.line(cx, 516, cx, d3 - 52, INK, 2, None, True)
    diamond(d3, ["Any review trigger?"], "grey", 150, 46)
    d3b = d3 + 46
    yes_no(cx + 150, d3, 700, d3, "yes", 0, -9)
    node(700, d3 - 36, 300, 72, "amber", "manual_review", "a person looks before any reply")
    yes_no(cx, d3b, cx, 706, "no", 16, 2)
    node(cx - 120, 706, 240, 62, "green", "auto_reply", "answered without a person")

    # triggers panel
    px, py, pw, ph = 32, 480, 222, 204
    s.rect(px, py, pw, ph, "#F7F8FA", C["grey"][1], 14, 1.4)
    s.text(px + 16, py + 28, "The five review triggers", 13.5, "700")
    for i, t in enumerate(["top probability below 0.45", "low and high both at least 0.30", "fewer than 4 words",
                           "heavily misspelled text", "text that is not English"]):
        yy = py + 58 + i * 28
        s.add(f'<circle cx="{px + 20}" cy="{yy - 4}" r="3.5" fill="{C["amber"][1]}"/>')
        s.text(px + 32, yy, t, 12.5, "400", INK)
    s.path(f"M{px + pw} {d3} H{cx - 150}", C["amber"][1], 1.6, "5 4", True)
    # footnote
    s.text(700, 700, "A low tier with a trigger is never auto-replied.", 12.5, "600", INK)
    s.text(700, 722, "Thresholds and trigger limits come from", 12.5, "400", MUTED)
    s.text(700, 740, "models/decision_config.json, tuned on", 12.5, "400", MUTED)
    s.text(700, 758, "the validation split only.", 12.5, "400", MUTED)
    s.save("decision-flow.svg")


if __name__ == "__main__":
    request_flow()
    decision_flow()
