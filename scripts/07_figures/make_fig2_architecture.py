"""Figure 2: CausalVisionRI three-channel architecture schematic.

Pure matplotlib patches, 183 mm double-column width, no data dependency.
Outputs 600 dpi PNG and vector PDF under wpac_causal_phase2/paper/figures/.
The layout audit checks text overflow, text collisions and connector routing.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path as MplPath

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "figures"
MM = 1 / 25.4
W, H = 183.0, 140.0

INK, INK_SOFT, INK_FAINT = "#252A30", "#4C5560", "#7B8590"
GREY_FC, GREY_EC = "#F2F3F4", "#A5ABB1"
V_EC, V_FC = "#4678A5", "#EEF4FA"
E_EC, E_FC = "#3E806D", "#EDF6F1"
C_EC, C_FC = "#A15B55", "#FBF0EE"
F_EC, F_FC = "#6B5A8E", "#F2EFF8"
O_EC, O_FC = "#8A6B2E", "#FFF8E8"
FLOW = "#58616B"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 9.4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})
fig = plt.figure(figsize=(W * MM, H * MM))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.set_aspect("equal")
ax.axis("off")

BOXES = {}
CONTAINERS = set()
TEXTS = []
ARROWS = []


def rbox(name, x, y, w, h, fc, ec, lw=0.9, r=1.2, ls="-", container=False):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
        fc=fc, ec=ec, lw=lw, ls=ls, zorder=2, joinstyle="round"))
    BOXES[name] = (x, y, w, h)
    if container:
        CONTAINERS.add(name)


def text(x, y, s, size=9.4, color=INK_SOFT, weight="normal", ha="center",
         va="center", parent=None, style="normal"):
    artist = ax.text(x, y, s, fontsize=size, color=color, fontweight=weight,
                     ha=ha, va=va, fontstyle=style, zorder=6)
    TEXTS.append((artist, parent))
    return artist


def block(name, title, lines=(), tsize=10.2, lsize=8.5, color=INK):
    x, y, w, h = BOXES[name]
    yc = y + h / 2
    if not lines:
        text(x + w / 2, yc, title, size=tsize, color=color,
             weight="bold", parent=name)
        return
    y_title = yc + (len(lines) - 1) * 4.6 / 2 + 1.5
    text(x + w / 2, y_title, title, size=tsize, color=color,
         weight="bold", parent=name)
    for i, line in enumerate(lines):
        text(x + w / 2, y_title - 4.6 - i * 4.6, line,
             size=lsize, color=INK_SOFT, parent=name)


def arrow(label, p0, p1, color=FLOW, lw=0.9, ms=6.0, ls="-",
          anchor=(True, True)):
    ax.add_patch(FancyArrowPatch(
        p0, p1, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color,
        linestyle=ls, shrinkA=0, shrinkB=0, zorder=4, capstyle="butt"))
    ARROWS.append((label, p0, p1, anchor))


def shaft(label, p0, p1, color=FLOW, lw=0.9, ls="-", anchor=(False, False)):
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=color, lw=lw, ls=ls,
            zorder=3, solid_capstyle="butt")
    ARROWS.append((label, p0, p1, anchor))


def route(label, points, color=FLOW, lw=0.9, ms=6.0, ls="-", radius=2.0):
    vertices = [points[0]]
    codes = [MplPath.MOVETO]
    for i in range(1, len(points) - 1):
        before, corner, after = points[i - 1], points[i], points[i + 1]
        vin = (before[0] - corner[0], before[1] - corner[1])
        vout = (after[0] - corner[0], after[1] - corner[1])
        din = (vin[0] ** 2 + vin[1] ** 2) ** 0.5
        dout = (vout[0] ** 2 + vout[1] ** 2) ** 0.5
        r = min(radius, din / 2, dout / 2)
        entry = (corner[0] + vin[0] / din * r, corner[1] + vin[1] / din * r)
        leave = (corner[0] + vout[0] / dout * r, corner[1] + vout[1] / dout * r)
        vertices.append(entry)
        codes.append(MplPath.LINETO)
        vertices.extend((corner, corner, leave))
        codes.extend((MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4))
    vertices.append(points[-1])
    codes.append(MplPath.LINETO)
    path = MplPath(vertices, codes)
    ax.add_patch(FancyArrowPatch(
        path=path, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color,
        linestyle=ls, shrinkA=0, shrinkB=0, zorder=4,
        capstyle="round", joinstyle="round"))
    ARROWS.append((label, points[0], points[1], (True, False)))
    for i in range(1, len(points) - 1):
        ARROWS.append((label, points[i], points[i + 1],
                       (False, i == len(points) - 2)))


channels = [
    ("vision", 108.0, V_EC, V_FC, "Satellite image encoding module"),
    ("environment", 74.0, E_EC, E_FC, "Environmental time-series encoding module"),
    ("causal", 40.0, C_EC, C_FC, "Causal graph encoding module"),
]
for name, y, ec, fc, heading in channels:
    rbox(f"{name}_channel", 4.0, y, 108.0, 24.0, fc, ec,
         lw=1.1, container=True)
    text(8.0, y + 20.5, heading, size=10.4, color=ec, weight="bold",
         ha="left", parent=f"{name}_channel")
    for suffix, x, w in (("input", 8.0, 27.0), ("encoder", 42.0, 29.0),
                         ("token", 78.0, 30.0)):
        rbox(f"{name}_{suffix}", x, y + 2.0, w, 16.0, "#FFFFFF", ec, lw=0.8)
    arrow(f"{name} input->encoder", (35.0, y + 10.0), (42.0, y + 10.0), color=ec)
    arrow(f"{name} encoder->token", (71.0, y + 10.0), (78.0, y + 10.0), color=ec)

block("vision_input", "TBB sequence", ["HURSAT-B1", "≤5 frames · 6 h"])
block("vision_encoder", "Vision encoder", ["LingBot ViT-B/16"])
block("vision_token", "Visual token", ["pooled"])
block("environment_input", "ERA5, OHC\nand track", ["21 variables", "5 history steps"], tsize=9.4)
block("environment_encoder", "MLP", ["256 hidden units"])
block("environment_token", "Environmental\ntoken")
block("causal_input", "Causal prior", ["87 directed edges", "8 trusted ΔV24 signs"])
block("causal_encoder", "GNN + readout", ["21 nodes + ΔV24", "shared histories"])
block("causal_token", "Causal token")

rbox("fusion", 118.0, 46.0, 35.0, 75.0, F_FC, F_EC, lw=1.1, container=True)
text(135.5, 115.0, "Gated\ncross-attention\nfusion", size=10.2, color=F_EC,
     weight="bold", parent="fusion")
text(135.5, 106.5, "Q: satellite image", size=8.5, color=INK_SOFT, parent="fusion")
text(135.5, 102.0, "K/V: environment + graph", size=8.5, color=INK_SOFT,
     parent="fusion")
rbox("attention", 121.0, 83.0, 29.0, 14.0, "#FFFFFF", F_EC, lw=0.8)
block("attention", "Cross-attention", ["4 heads · d=256"], tsize=10.0, lsize=8.3)
rbox("gate", 121.0, 60.0, 29.0, 14.0, "#FFFFFF", F_EC, lw=0.8)
block("gate", "Row-wise gate g", ["+ residual link"], tsize=10.0, lsize=8.3)
text(135.5, 52.0, "fused representation", size=8.2, color=INK_FAINT,
     style="italic", parent="fusion")

arrow("visual token->fusion", (108.0, 118.0), (118.0, 118.0), color=V_EC)
arrow("environment token->fusion", (108.0, 84.0), (118.0, 84.0), color=E_EC)
arrow("causal token->fusion", (108.0, 50.0), (118.0, 50.0), color=C_EC)
route("shared histories->GNN",
      [(21.5, 76.0), (21.5, 69.0), (73.0, 69.0), (73.0, 55.0), (71.0, 55.0)],
      color=E_EC, lw=0.8, ms=5.5, ls=(0, (2.0, 1.5)))
text(47.25, 71.5, "shared histories", size=8.2, color=E_EC)

rbox("prediction", 158.0, 55.0, 21.0, 60.0, O_FC, O_EC, lw=1.1, container=True)
text(168.5, 110.5, "Prediction", size=10.4, color=O_EC, weight="bold",
     parent="prediction")
rbox("ri_output", 160.0, 88.0, 17.0, 17.0, "#FFFFFF", O_EC, lw=0.8)
block("ri_output", "24-h RI", ["probability"], tsize=10.0, lsize=8.3)
rbox("dv_output", 160.0, 64.0, 17.0, 17.0, "#FFFFFF", O_EC, lw=0.8)
block("dv_output", "ΔV24", ["regression", "auxiliary"], tsize=10.0, lsize=8.3)
arrow("fusion->RI", (153.0, 96.0), (160.0, 96.0), color=O_EC)
arrow("fusion->DV", (153.0, 73.0), (160.0, 73.0), color=O_EC)

rbox("constraints", 4.0, 18.0, 175.0, 17.0, C_FC, C_EC, lw=1.0, container=True)
text(8.0, 31.5, "Causal constraints during training", size=10.2, color=C_EC,
     weight="bold", ha="left", parent="constraints")
text(8.0, 23.5, "weights below;\n×0.01 in fine-tuning", size=8.0,
     color=INK_SOFT, ha="left", parent="constraints")
for name, x, title in (
    ("adjacency", 44.0, "Adjacency CE · 1.0"),
    ("sign", 94.0, "Sign–gradient · 2.0"),
    ("counterfactual", 144.0, "Counterfactual · 0.02"),
):
    rbox(name, x, 20.0, 33.0, 9.0, "#FFFFFF", C_EC, lw=0.8)
    block(name, title, tsize=8.7, color=C_EC)
arrow("prior targets->constraints", (21.5, 42.0), (21.5, 35.0), color=C_EC,
      lw=0.9, ms=6.0, anchor=(True, True))
arrow("adjacency->GNN", (57.0, 35.0), (57.0, 42.0), color=C_EC,
      lw=0.8, ms=5.5)
arrow("sign+CF->DV", (168.5, 35.0), (168.5, 64.0), color=C_EC,
      lw=0.8, ms=5.5)

rbox("ensemble", 4.0, 3.0, 175.0, 12.0, GREY_FC, GREY_EC, lw=0.8)
text(91.5, 11.0, "Final RI warning: top-5 equal-weight ensemble",
     size=10.2, color=INK, weight="bold", parent="ensemble")
text(91.5, 6.5, "members selected on inner 2018–2019; worst-year-first BSS",
     size=8.5, color=INK_SOFT, parent="ensemble")
route("RI->ensemble", [(177.0, 96.0), (180.5, 96.0), (180.5, 9.0), (179.0, 9.0)],
      lw=0.8, ms=5.5, ls=(0, (2.0, 1.5)))


def rect_distance(x, y, rect):
    rx, ry, rw, rh = rect
    dx = max(rx - x, 0.0, x - (rx + rw))
    dy = max(ry - y, 0.0, y - (ry + rh))
    if dx == 0 and dy == 0:
        return min(x - rx, rx + rw - x, y - ry, ry + rh - y)
    return (dx ** 2 + dy ** 2) ** 0.5


def audit():
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    problems, extents = [], []
    for artist, parent in TEXTS:
        bb = artist.get_window_extent(renderer)
        (x0, y0), (x1, y1) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
        rect = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        extents.append((artist.get_text(), rect))
        if rect[0] < 0.2 or rect[1] < 0.2 or rect[2] > W - 0.2 or rect[3] > H - 0.2:
            problems.append(f"text off canvas: {artist.get_text()!r}")
        if parent:
            px, py, pw, ph = BOXES[parent]
            if (rect[0] < px - 0.3 or rect[1] < py - 0.3
                    or rect[2] > px + pw + 0.3 or rect[3] > py + ph + 0.3):
                problems.append(f"text overflows {parent}: {artist.get_text()!r}")
    for i, (_, a) in enumerate(extents):
        for _, b in extents[i + 1:]:
            ox = min(a[2], b[2]) - max(a[0], b[0])
            oy = min(a[3], b[3]) - max(a[1], b[1])
            if ox > 0.5 and oy > 0.5:
                problems.append("text overlap")
    for label, p0, p1, anchors in ARROWS:
        for tag, point, enabled in (("start", p0, anchors[0]), ("end", p1, anchors[1])):
            if enabled and min(rect_distance(*point, rect) for rect in BOXES.values()) > 0.35:
                problems.append(f"connector {label} {tag} touches no block")
        for k in range(1, 24):
            t = k / 24
            x = p0[0] + (p1[0] - p0[0]) * t
            y = p0[1] + (p1[1] - p0[1]) * t
            for name, rect in BOXES.items():
                if name in CONTAINERS:
                    continue
                bx, by, bw, bh = rect
                if bx + 0.6 < x < bx + bw - 0.6 and by + 0.6 < y < by + bh - 0.6:
                    problems.append(f"connector {label} crosses {name}")
    return problems


problems = audit()
if problems:
    raise RuntimeError("\n".join(problems))
print(f"layout audit: {len(TEXTS)} text runs, {len(ARROWS)} connectors, 0 problems")


def save(stem):
    import os
    import tempfile
    import time
    FIG.mkdir(parents=True, exist_ok=True)
    for suffix, kwargs in ((".png", {"dpi": 600}), (".pdf", {})):
        destination = FIG / f"{stem}{suffix}"
        fd, temporary = tempfile.mkstemp(suffix=suffix, dir=str(FIG))
        os.close(fd)
        try:
            fig.savefig(temporary, facecolor="white", **kwargs)
            for _ in range(10):
                try:
                    os.replace(temporary, destination)
                    break
                except OSError:
                    time.sleep(0.5)
            else:
                raise RuntimeError(f"could not write {destination}")
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        print("wrote", destination)


save("fig2_architecture")
