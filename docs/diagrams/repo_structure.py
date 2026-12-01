"""Draws docs/images/repo-structure.svg: the repository tree with one line on what each part is for.

    python docs/diagrams/repo_structure.py

Plain SVG written by hand (no third-party library). Edit TREE when the layout changes.
"""
from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "images" / "repo-structure.svg"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, 'Liberation Mono', monospace"
SANS = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
INK, MUTED, LINE = "#1F2328", "#57606A", "#D0D7DE"
EXT = {"py": "#3776AB", "md": "#57606A", "yml": "#8250DF", "yaml": "#8250DF", "json": "#BF8700", "toml": "#9A6700",
       "txt": "#57606A", "csv": "#1A7F37", "jsonl": "#BF8700", "pkl": "#CF222E", "npz": "#CF222E", "ipynb": "#E36209",
       "sh": "#1A7F37", "cast": "#0969DA", "svg": "#8250DF", "png": "#0969DA", "gif": "#0969DA", "env": "#57606A"}
# folder colour, band colour
GROUPS = {"src": ("#0969DA", "#E8F0FE"), "training": ("#BC4C00", "#FFF4E8"), "evaluation": ("#BC4C00", "#FFF4E8"),
          "deploy": ("#8250DF", "#F3EEFF"), ".github": ("#8250DF", "#F3EEFF"), "tests": ("#1A7F37", "#E9F6EC"),
          "models": ("#CF222E", "#FDEEEE"), "data": ("#9A6700", "#FFF8E1"), "results": ("#9A6700", "#FFF8E1"),
          "docs": ("#57606A", "#F3F4F6"), "notebooks": ("#57606A", None)}

D, F = "dir", "file"
TREE = ("hybrid-complaint-risk-ai", D, "", [
    ("README.md", F, "the project write-up", []),
    ("Dockerfile", F, "the serving image (CPU PyTorch, int8 weights)", []),
    ("pyproject.toml", F, "package metadata and the install extras", []),
    ("requirements.txt", F, "pinned runtime dependencies", []),
    ("src/hybrid_risk/", D, "the service", [
        ("decision.py", F, "calibration, thresholds, review triggers (pure NumPy)", []),
        ("hybrid_inference.py", F, "one request end to end", []),
        ("llm_explainer.py", F, "Bedrock call, validators, retry, local fallback", []),
        ("compact_transformer.py", F, "int8 DistilBERT storage and loader", []),
        ("app.py", F, "FastAPI: /predict, /stats, auth, safe errors", []),
        ("monitoring.py", F, "drift monitor and CloudWatch metric lines", []),
        ("text_checks.py", F, "noisy-text and non-English triggers", []),
        ("risk_common.py", F, "constants and the rating-to-tier label", []),
        ("__main__.py", F, "the python -m hybrid_risk command line", []),
    ]),
    ("training/", D, "reproducible training and tuning", [
        ("make_splits.py", F, "stratified 70/15/15 split", []),
        ("train_transformer_model.py", F, "fine-tune DistilBERT", []),
        ("tune_decision.py", F, "temperature and thresholds, validation only", []),
        ("generate_synthetic.py", F, "LLM-written sarcasm and negation data", []),
        ("train_classical_model.py", F, "TF-IDF + Logistic Regression baseline", []),
        ("train_rnn_model.py", F, "LSTM baseline", []),
    ]),
    ("evaluation/", D, "evidence", [
        ("evaluate_hybrid.py", F, "test metrics, triage, baselines, ablations", []),
        ("evaluate_robustness.py", F, "bootstrap intervals and subgroups", []),
        ("evaluate_behaviour.py", F, "CheckList-style probes", []),
        ("evaluate_synthetic.py", F, "held-out sarcasm and negation set", []),
        ("evaluate_llm.py", F, "explanation layer against a templated baseline", []),
        ("judge_explanations.py", F, "LLM-judge proxy", []),
        ("load_test.py", F, "latency and throughput", []),
    ]),
    ("deploy/", D, "infrastructure as code", [
        ("ecs-fargate.yaml", F, "the whole stack: ECS, ALB, CloudFront, WAF, alarms", []),
        ("github-oidc.yaml", F, "keyless deploy role for GitHub Actions", []),
    ]),
    (".github/workflows/", D, "CI/CD", [
        ("ci.yml", F, "tests, template lint and data rebuild on every push", []),
        ("deploy.yml", F, "build, push to ECR, deploy and smoke-test", []),
    ]),
    ("tests/", D, "97 tests", [
        ("test_*.py", F, "decision, explainer, API, monitoring, CLI, behaviour", []),
    ]),
    ("models/", D, "trained artifacts", [
        ("transformer_assets/", D, "int8 weights (60 MB), tokenizer and config", []),
        ("decision_config.json", F, "tuned temperature, thresholds, trigger limits", []),
        ("classical_model.pkl", F, "baseline, kept for comparisons", []),
    ]),
    ("data/", D, "inputs", [
        ("raw/", D, "the public reviews CSV", []),
        ("synthetic/", D, "LLM-written sarcasm and negation (train, dev, test)", []),
        ("samples/", D, "bundled example inputs and outputs", []),
    ]),
    ("results/", D, "every number in the README, as JSON", []),
    ("docs/", D, "pictures and how they are made", [
        ("diagrams/", D, "architecture, charts, badges and this tree, as code", []),
        ("demo/", D, "asciinema scripts and the raw recordings", []),
        ("images/", D, "generated figures and the demo GIF", []),
    ]),
    ("notebooks/", D, "data exploration", []),
])

ROW, X0 = 30, 34


def folder(x, y, color):
    return (f'<path d="M{x} {y + 4} a2 2 0 0 1 2-2 h5 l2 2.5 h9 a2 2 0 0 1 2 2 v10 a2 2 0 0 1-2 2 h-16 a2 2 0 0 1-2-2 z" '
            f'fill="{color}" fill-opacity="0.9"/>')


def file_icon(x, y, name):
    ext = name.rsplit(".", 1)[-1] if "." in name else ""
    color = EXT.get(ext, "#57606A")
    label = ext[:4] if ext and len(ext) <= 5 else "txt"
    if name == "Dockerfile":
        color, label = "#0969DA", "dock"
    if name.startswith("test_"):
        color, label = EXT["py"], "py"
    return (f'<rect x="{x}" y="{y + 3}" width="20" height="14" rx="3" fill="{color}"/>'
            f'<text x="{x + 10}" y="{y + 13.4}" font-family="{SANS}" font-size="7.5" font-weight="700" fill="#fff" text-anchor="middle">{escape(label)}</text>')


def render():
    parts, bands = [], []
    row = [0]

    def walk(node, depth, prefix, group, last):
        name, kind, desc, kids = node
        i = row[0]
        row[0] += 1
        y = 40 + i * ROW
        if depth > 0:
            # tree connectors
            for lvl, more in enumerate(prefix):
                if more:
                    x = X0 + lvl * 26
                    parts.append(f'<line x1="{x}" y1="{y}" x2="{x}" y2="{y + ROW}" stroke="{LINE}" stroke-width="1.5"/>')
            x = X0 + (depth - 1) * 26
            parts.append(f'<path d="M{x} {y} V{y + ROW / 2} H{x + 12}" fill="none" stroke="{LINE}" stroke-width="1.5"/>')
            if not last:
                parts.append(f'<line x1="{x}" y1="{y + ROW / 2}" x2="{x}" y2="{y + ROW}" stroke="{LINE}" stroke-width="1.5"/>')
        ix = X0 + 16 + (depth - 1) * 26 if depth else 24
        fcolor = GROUPS.get(group, ("#57606A", None))[0]
        bold = "700" if kind == D else "500"
        if kind == D:
            parts.append(folder(ix, y + 5, fcolor if depth else INK))
        else:
            parts.append(file_icon(ix, y + 5, name))
        tx = ix + 28
        parts.append(f'<text x="{tx}" y="{y + 20}" font-family="{MONO}" font-size="13.5" font-weight="{bold}" '
                     f'fill="{fcolor if kind == D and depth else INK}">{escape(name)}</text>')
        if desc:
            parts.append(f'<text x="360" y="{y + 20}" font-family="{SANS}" font-size="13" fill="{MUTED}">{escape(desc)}</text>')
        start = i
        for k, kid in enumerate(kids):
            g = group
            if depth == 0:
                g = kid[0].split("/")[0]
            walk(kid, depth + 1, prefix + ([] if depth == 0 else [not last]), g, k == len(kids) - 1)
        if depth == 1 and kids and GROUPS.get(group, (0, None))[1]:
            bands.append((start, row[0] - 1, GROUPS[group][1]))

    walk(TREE, 0, [], "", True)
    h = 40 + row[0] * ROW + 20
    band_svg = "".join(f'<rect x="14" y="{40 + a * ROW + 1}" width="872" height="{(b - a + 1) * ROW - 2}" rx="8" fill="{c}"/>'
                       for a, b, c in bands)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="900" height="{h}" viewBox="0 0 900 {h}" role="img" aria-label="Repository structure">'
            f'<rect x="0.75" y="0.75" width="898.5" height="{h - 1.5}" rx="12" fill="#ffffff" stroke="{LINE}" stroke-width="1.5"/>'
            f'{band_svg}{"".join(parts)}</svg>')


if __name__ == "__main__":
    OUT.write_text(render())
    print("wrote", OUT)
