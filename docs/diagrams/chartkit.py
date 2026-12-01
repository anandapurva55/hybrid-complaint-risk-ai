"""A tiny pixel-coordinate drawing kit on top of matplotlib, used by plot_results.py.

Everything is placed in pixels (origin top-left, one unit = one pixel at 100 dpi) so that rounded bars
stay round and the layout is predictable. Figures are saved at 2x for sharp text.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

BG, INK, MUTED, FAINT, GRID, CHIP = "#FCFCFA", "#1F2A44", "#5B6478", "#8D94A6", "#E8EAF2", "#EEF0F8"
BLUE, ORANGE, PINK, GREEN, PURPLE, GOLD, GREY, RED = (
    "#2B78D6", "#E5862B", "#E57BA6", "#1DB07A", "#6352D6", "#EDA200", "#B4B8C5", "#D9534F")
LIGHT_BLUE, TEAL = "#9CC3F0", "#7FCFB8"

for _name in ("Helvetica Neue", "Helvetica", "Arial"):
    if any(f.name == _name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = _name
        break
else:
    plt.rcParams["font.family"] = "DejaVu Sans"

PT = 0.72  # points per pixel at 100 dpi


class Canvas:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.fig = plt.figure(figsize=(w / 100, h / 100), dpi=100, facecolor=BG)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, w)
        self.ax.set_ylim(h, 0)
        self.ax.axis("off")

    def text(self, x, y, s, size=15, color=INK, weight="normal", ha="left", va="center", **kw):
        return self.ax.text(x, y, s, fontsize=size * PT, color=color, fontweight=weight, ha=ha, va=va, zorder=6, **kw)

    def rect(self, x, y, w, h, color, radius=None, alpha=1.0, edge=None, lw=0):
        r = h / 2 if radius is None else radius
        r = min(r, w / 2, h / 2)
        p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", facecolor=color,
                           edgecolor=edge or "none", linewidth=lw, alpha=alpha, zorder=3)
        self.ax.add_patch(p)
        return p

    def square_left_bar(self, x, y, w, h, color):
        """Bar with a rounded right end and a square left end (for bars that grow from an axis)."""
        r = min(h / 2, w)
        self.rect(x, y, w, h, color, radius=r)
        self.ax.add_patch(Rectangle((x, y), min(r, w), h, facecolor=color, edgecolor="none", zorder=3))

    def line(self, x1, y1, x2, y2, color=GRID, lw=1.5, z=1):
        self.ax.plot([x1, x2], [y1, y2], color=color, linewidth=lw * PT, solid_capstyle="butt", zorder=z)

    def chip(self, cx, cy, s, r=17):
        self.rect(cx - r, cy - r, 2 * r, 2 * r, CHIP, radius=r)
        self.text(cx, cy, s, 15, MUTED, "bold", "center")

    def title(self, title, subtitle=None):
        self.text(48, 52, title, 30, INK, "bold")
        if subtitle:
            self.text(48, 90, subtitle, 17, MUTED)

    def save(self, path):
        self.fig.savefig(path, dpi=200, facecolor=BG)
        plt.close(self.fig)


def axis_ticks(c, x0, x1, y_top, y_bottom, vmax, step, fmt="{:g}", label=None):
    """Vertical grid lines with tick labels under them, for a horizontal-bar chart."""
    n = int(round(vmax / step))
    for i in range(n + 1):
        x = x0 + (x1 - x0) * i / n
        c.line(x, y_top, x, y_bottom, GRID, 1.5)
        c.text(x, y_bottom + 22, fmt.format(i * step), 15, MUTED, ha="center")
    if label:
        c.text((x0 + x1) / 2, y_bottom + 56, label, 16, MUTED, ha="center")
