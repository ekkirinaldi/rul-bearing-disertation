"""3D illustrations for the storytelling booklet (cerita-algoritma.md).

Every figure except sae_bpfx_hitrate.png is a conceptual illustration drawn
from synthetic data. The hit-rate figure reads the SAE-BPFx results in
research/Mamba-xLSTM/results/bpfx_mapping.

Run from anywhere:  python3 make_figures.py
"""
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

OUT = pathlib.Path(__file__).resolve().parent
REPO = OUT.parents[2]
BPFX = REPO / "research/Mamba-xLSTM/results/bpfx_mapping"

FONTDIR = "/System/Library/Fonts/Supplemental/"
for f in ("Times New Roman.ttf", "Times New Roman Italic.ttf",
          "Times New Roman Bold.ttf", "Times New Roman Bold Italic.ttf"):
    try:
        fm.fontManager.addfont(FONTDIR + f)
    except FileNotFoundError:
        pass

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 8,
    "axes.labelsize": 7.5,
    "axes.titlesize": 8.5,
    "mathtext.fontset": "custom",
    "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic",
    "mathtext.bf": "Times New Roman:bold",
    "axes.unicode_minus": False,
})

ACC = "#1f4e79"
ACC2 = "#5b8ec2"
ORG = "#d9822b"
GRN = "#4a8c5c"
RED = "#b03a2e"
GRY = "#8a94a6"
INK = "#1d2433"
CMAP = LinearSegmentedColormap.from_list("acc", ["#e8f0f8", "#7fa7cf", ACC])
CMAP2 = LinearSegmentedColormap.from_list("heat", ["#e8f0f8", "#9bbad8", ORG])

def _id_number(x, _=None):
    """Indonesian tick: decimal comma, thousands point (1.200, 0,75)."""
    if abs(x) >= 1000 and float(x).is_integer():
        return f"{int(x):,}".replace(",", ".")
    return f"{x:.6g}".replace(".", ",")


comma = FuncFormatter(_id_number)
rng = np.random.default_rng(7)


def it(s):
    """Italic English term inside a mixed label (mathtext keeps the spacing)."""
    return r"$\mathit{" + s.replace(" ", r"\ ") + "}$"


def style(ax, elev=22, azim=-58, ticks=True, zoom=0.84):
    ax.view_init(elev, azim)
    ax.set_box_aspect(None, zoom=zoom)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor((0.975, 0.98, 0.99, 1))
        a.pane.set_edgecolor("#d5dbe3")
        a._axinfo["grid"].update(color="#e3e7ee", linewidth=0.5)
        a.set_major_formatter(comma)
        a.set_major_locator(MaxNLocator(4))
        a.labelpad = -2
    ax.tick_params(labelsize=6.2, pad=-1)
    if not ticks:
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_zticklabels([])


def save(fig, name):
    """Save, then crop the empty margin that 3D axes leave around the drawing."""
    from PIL import Image, ImageChops

    path = OUT / name
    fig.savefig(path, dpi=220, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    im = Image.open(path).convert("RGB")
    diff = ImageChops.difference(im, Image.new("RGB", im.size, "white"))
    box = diff.convert("L").point(lambda v: 255 if v > 12 else 0).getbbox()
    if box:
        m = 18
        box = (max(box[0] - m, 0), max(box[1] - m, 0),
               min(box[2] + m, im.width), min(box[3] + m, im.height))
        im.crop(box).save(path)
    print("wrote", name)


def shade(color, k):
    r, g, b = to_rgb(color)
    return (min(r * k, 1), min(g * k, 1), min(b * k, 1))


def cuboid(ax, x0, y0, z0, dx, dy, dz, color, alpha=0.95):
    x1, y1, z1 = x0 + dx, y0 + dy, z0 + dz
    faces = [
        ([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], 1.18),  # top
        ([(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)], 1.0),   # front (x0)
        ([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], 0.82),  # side (y0)
        ([(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)], 0.9),
        ([(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)], 0.75),
        ([(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)], 0.7),
    ]
    for verts, k in faces:
        ax.add_collection3d(Poly3DCollection(
            [verts], facecolor=shade(color, k), edgecolor="white",
            linewidths=0.4, alpha=alpha))


def ribbon(ax, x, y, z, color, lw=1.0, alpha=0.25, base=0.0):
    """A line at constant y with the area down to `base` filled."""
    ax.plot(x, np.full_like(x, y), z, color=color, lw=lw)
    verts = [list(zip(x, np.full_like(x, y), z)) +
             list(zip(x[::-1], np.full_like(x, y), np.full_like(x, base)))]
    ax.add_collection3d(Poly3DCollection(verts, facecolor=color, alpha=alpha,
                                         edgecolor="none"))


# ---------------------------------------------------------------- diagnosis

def legend_below(fig, handles, ncol=4):
    fig.legend(handles=handles, loc="lower center", ncol=ncol, frameon=False,
               fontsize=6.8, handlelength=1.6, columnspacing=1.2,
               bbox_to_anchor=(0.5, 0.03))


# ---------------------------------------------------------------- diagnosis

def fig_svm():
    n = 70
    r_in = np.abs(rng.normal(0.35, 0.13, n))
    th = rng.uniform(0, 2 * np.pi, n)
    xin = np.c_[r_in * np.cos(th), r_in * np.sin(th)]
    r_out = rng.normal(1.2, 0.12, n)
    th2 = rng.uniform(0, 2 * np.pi, n)
    xout = np.c_[r_out * np.cos(th2), r_out * np.sin(th2)]
    gamma, cut = 1.2, 0.45
    rad = np.sqrt(-np.log(cut) / gamma)

    fig = plt.figure(figsize=(5.8, 2.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.6], wspace=0.08)
    ax1 = fig.add_subplot(gs[0])
    ax1.scatter(*xin.T, s=8, c=ACC)
    ax1.scatter(*xout.T, s=9, c=ORG, marker="^")
    t = np.linspace(0, 2 * np.pi, 200)
    ax1.plot(rad * np.cos(t), rad * np.sin(t), ls="--", c=GRN, lw=1)
    ax1.set_aspect("equal")
    ax1.set_xlabel(it("Feature") + " 1, misalnya kurtosis")
    ax1.set_ylabel(it("Feature") + " 2, misalnya RMS")
    ax1.set_title(it("Feature") + " " + it("space") + " asli")
    ax1.tick_params(labelsize=6.2)
    ax1.xaxis.set_major_formatter(comma)
    ax1.yaxis.set_major_formatter(comma)
    for side in ("top", "right"):
        ax1.spines[side].set_visible(False)

    ax2 = fig.add_subplot(gs[1], projection="3d")
    zf = lambda X: np.exp(-gamma * (X ** 2).sum(1))
    g = np.linspace(-1.6, 1.6, 31)
    GX, GY = np.meshgrid(g, g)
    ax2.plot_wireframe(GX, GY, np.exp(-gamma * (GX ** 2 + GY ** 2)), color=GRY,
                       lw=0.3, alpha=0.45, rstride=3, cstride=3)
    ax2.plot_surface(GX, GY, np.full_like(GX, cut), color=GRN, alpha=0.2, lw=0)
    ax2.scatter(*xin.T, zf(xin), s=7, c=ACC, depthshade=False)
    ax2.scatter(*xout.T, zf(xout), s=8, c=ORG, marker="^", depthshade=False)
    ax2.set_title("Setelah " + it("kernel") + " RBF", pad=0)
    ax2.set_zlabel("Dimensi tambahan")
    style(ax2, elev=18, azim=-55, zoom=1.08)
    legend_below(fig, [
        Line2D([], [], marker="o", ls="", c=ACC, ms=4, label="Normal"),
        Line2D([], [], marker="^", ls="", c=ORG, ms=4, label="Rusak"),
        Line2D([], [], ls="--", c=GRN, label=it("Decision") + " " + it("boundary") + " (kiri)"),
        Patch(color=GRN, alpha=0.3, label=it("Hyperplane") + " (kanan)")])
    fig.subplots_adjust(bottom=0.24)
    save(fig, "svm_kernel.png")


def fig_lr():
    n = 60
    a = rng.normal([-0.8, -0.6], 0.55, (n, 2))
    b = rng.normal([0.9, 0.7], 0.55, (n, 2))
    w, c = np.array([2.3, 1.7]), -0.1
    sig = lambda X: 1 / (1 + np.exp(-(X @ w + c)))
    lim = 2.2
    g = np.linspace(-lim, lim, 45)
    GX, GY = np.meshgrid(g, g)
    P = sig(np.c_[GX.ravel(), GY.ravel()]).reshape(GX.shape)
    a, b = a[np.all(np.abs(a) < lim, 1)], b[np.all(np.abs(b) < lim, 1)]

    # decision boundary: w.x + c = 0, clipped to the plotted square
    bx = np.linspace(-lim, lim, 200)
    by = -(c + w[0] * bx) / w[1]
    keep = np.abs(by) <= lim
    bx, by = bx[keep], by[keep]

    fig = plt.figure(figsize=(4.6, 3.3))
    ax = fig.add_subplot(projection="3d", computed_zorder=False)
    ax.plot_surface(GX, GY, P, cmap=CMAP, alpha=0.55, lw=0, antialiased=True, zorder=1)
    ax.plot(bx, by, np.zeros_like(bx), c=GRN, lw=1.0, ls="--", zorder=2)
    ax.scatter(*a.T, np.zeros(len(a)), s=8, c=ACC, depthshade=False, zorder=3)
    ax.scatter(*b.T, np.ones(len(b)), s=10, c=ORG, marker="^", depthshade=False, zorder=3)
    ax.plot(bx, by, np.full_like(bx, 0.5), c=GRN, lw=2.0, zorder=4)
    i = len(bx) // 2
    ax.plot([bx[i]] * 2, [by[i]] * 2, [0, 0.5], c=GRN, lw=0.7, ls=":", zorder=4)
    ax.set_xlabel("Kurtosis")
    ax.set_ylabel("RMS")
    ax.set_zlabel("Peluang rusak")
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(0, 1)
    style(ax, elev=20, azim=-62)
    legend_below(fig, [
        Line2D([], [], marker="o", ls="", c=ACC, ms=4, label="Normal (label 0)"),
        Line2D([], [], marker="^", ls="", c=ORG, ms=4, label="Rusak (label 1)"),
        Line2D([], [], c=GRN, lw=2.0, label=it("Decision boundary") + " (peluang 0,5)")], ncol=3)
    save(fig, "lr_sigmoid.png")


def fig_trees():
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier

    X = rng.uniform(-2, 2, (500, 2))
    y = ((X[:, 0] + 0.55 * X[:, 1] ** 2 + rng.normal(0, 0.45, 500)) > 0.6).astype(int)
    g = np.linspace(-2, 2, 70)
    GX, GY = np.meshgrid(g, g)
    G = np.c_[GX.ravel(), GY.ravel()]
    models = [
        (it("Decision Tree"), DecisionTreeClassifier(max_depth=4, random_state=0)),
        (it("Random Forest"), RandomForestClassifier(n_estimators=80, max_depth=5, random_state=0)),
        ("XGBoost (" + it("boosting") + ")",
         GradientBoostingClassifier(n_estimators=120, max_depth=2, learning_rate=0.15, random_state=0)),
    ]
    fig = plt.figure(figsize=(5.9, 2.5))
    for i, (title, m) in enumerate(models, 1):
        m.fit(X, y)
        P = m.predict_proba(G)[:, 1].reshape(GX.shape)
        ax = fig.add_subplot(1, 3, i, projection="3d")
        ax.plot_surface(GX, GY, P, cmap=CMAP2, lw=0, antialiased=False,
                        rstride=1, cstride=1, alpha=0.95)
        ax.set_title(title, pad=0)
        ax.set_xlabel("Kurtosis", labelpad=-12)
        ax.set_ylabel("RMS", labelpad=-12)
        ax.set_zlim(0, 1)
        style(ax, elev=28, azim=-60, ticks=False, zoom=0.78)
    fig.subplots_adjust(wspace=0.0, left=0, right=1)
    save(fig, "tree_models.png")


def fig_wdcnn():
    from mpl_toolkits.mplot3d import proj3d
    fig = plt.figure(figsize=(5.9, 3.4))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], projection="3d")
    L = 12.0
    yy = np.linspace(0, L, 900)
    sig = 0.15 * rng.normal(size=yy.size)
    for c in np.arange(0.6, L, 1.55):
        m = yy >= c
        sig[m] += 0.9 * np.exp(-(yy[m] - c) * 9) * np.sin((yy[m] - c) * 60)
    ax.plot(np.zeros_like(yy), yy, 1.2 + 0.55 * sig, color=INK, lw=0.5)
    kw = 0.9  # drawn wider than scale so it stays visible
    y0 = 3.0
    ax.add_collection3d(Poly3DCollection(
        [[(0, y0, 0.2), (0, y0 + kw, 0.2), (0, y0 + kw, 2.2), (0, y0, 2.2)]],
        facecolor=ORG, alpha=0.35, edgecolor=ORG))
    blocks = [(2.0, 8.0, 0.9), (3.4, 5.0, 1.4), (4.6, 3.4, 1.9), (5.7, 2.2, 2.3), (6.7, 1.3, 2.3)]
    for i, (x, ln, h) in enumerate(blocks):
        cuboid(ax, x, (L - ln) / 2, 0.2, 0.42, ln, h, ORG if i == 0 else ACC2)
    for zz in (0.2, 2.2):
        ax.plot([0, 2.0], [y0 + kw / 2, 2.2], [zz, 0.2 + zz * 0.4], color=ORG, lw=0.5, ls=":")
    cuboid(ax, 7.9, L / 2 - 0.25, 0.2, 0.25, 0.5, 2.6, GRY)
    probs = np.array([0.01, 0.01, 0.02, 0.01, 0.86, 0.02, 0.03, 0.01, 0.02, 0.01])
    for k, p in enumerate(probs):
        cuboid(ax, 9.0, 3.6 + k * 0.5, 0.2, 0.3, 0.32, 0.2 + 2.6 * p,
               RED if p == probs.max() else GRY)
    ax.set_xlim(0, 9.6)
    ax.set_ylim(0, L)
    ax.set_zlim(-0.5, 3.4)
    ax.set_box_aspect((9.6, L, 3.9), zoom=1.0)
    ax.set_axis_off()
    ax.view_init(24, -62)
    fig.canvas.draw()
    proj = ax.get_proj()
    # each label sits beside its part with a leader line, so no key is needed;
    # anchors use projected data coordinates, which survive the tight crop
    labels = [
        ((0, 0.3, 1.0), (-6, -34), it("Raw") + " " + it("signal") + "\n2.048 titik"),
        ((0, y0 + kw / 2, 2.2), (-22, 34), it("Kernel") + " 64 titik,\n" + it("stride") + " 16"),
        ((2.0, 2.4, 0.5), (-8, -30), it("Layer") + " pertama"),
        ((4.8, 7.4, 2.1), (-10, 46), it("Convolution") + " dan " + it("pooling") + "\nberulang"),
        ((7.9 + 0.12, L / 2, 2.8), (6, 30), "FC"),
        ((9.15, 3.6 + 4 * 0.5 + 0.16, 2.45), (40, 12),
         "Peluang 10 kelas,\nmerah = kelas terpilih"),
    ]
    for (x, y, z), (dx, dy), text in labels:
        x2, y2, _ = proj3d.proj_transform(x, y, z, proj)
        ax.annotate(text, xy=(x2, y2), xycoords="data",
                    xytext=(dx, dy), textcoords="offset points",
                    fontsize=7.2, ha="center", va="bottom" if dy > 0 else "top",
                    linespacing=1.25, color=INK, annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", lw=0.5, color=GRY, shrinkA=1, shrinkB=1))
    save(fig, "wdcnn_blocks.png")


def impulse_signature(p, centers, width=40, freq=0.25):
    s = np.zeros_like(p, dtype=float)
    for c, a in centers:
        m = p >= c
        s[m] += a * np.exp(-(p[m] - c) / width) * np.abs(np.sin((p[m] - c) * freq))
    return s


def fig_fsm_waterfall():
    p = np.arange(2048).astype(float)
    background = 0.35 * np.exp(-((p - 1024) / 700) ** 2)
    sigt = background + impulse_signature(p, [(310, 1.0), (930, 0.85), (1610, 0.95)])
    fig = plt.figure(figsize=(5.6, 3.2))
    ax = fig.add_subplot(projection="3d")
    ys = np.arange(1.5, 8.5, 1.0)
    for y in ys[::-1]:
        noisy = np.abs(sigt * rng.uniform(0.6, 1.2) + rng.normal(0, 0.16, p.size))
        noisy += (rng.uniform(size=p.size) > 0.997) * rng.uniform(0.5, 1.1, p.size)
        ribbon(ax, p[::6], y, noisy[::6], GRY, lw=0.4, alpha=0.08)
    ribbon(ax, p[::2], 0, sigt[::2], ACC, lw=1.4, alpha=0.35)
    ax.set_xlabel("Posisi titik dalam segmen")
    ax.set_ylabel("Sinyal uji (" + it("test") + " " + it("signal") + ")")
    ax.set_zlabel("|SHAP|")
    style(ax, elev=26, azim=-62, zoom=0.82)
    ax.set_yticks([0] + list(ys))
    ax.set_yticklabels(["FSM"] + [str(i + 1) for i in range(len(ys))], fontsize=6.2)
    legend_below(fig, [
        Line2D([], [], c=GRY, lw=0.8, label="Penjelasan SHAP per sinyal (berisik)"),
        Line2D([], [], c=ACC, lw=1.6, label="Rata-rata kelas " + it("outer race") + " = FSM")],
        ncol=2)
    save(fig, "fsm_waterfall.png")


def fig_fsm_classes():
    p = np.arange(2048).astype(float)
    background = 0.45 * np.exp(-((p - 1024) / 650) ** 2)
    classes = [
        ("Normal", GRY, []),
        (it("Inner race"), GRN, [(420, 0.55), (1180, 0.5)]),
        (it("Outer race"), ACC, [(310, 0.75), (930, 0.6), (1610, 0.7)]),
        (it("Ball"), ORG, [(760, 0.5), (1490, 0.45)]),
    ]
    fig = plt.figure(figsize=(5.6, 3.2))
    ax = fig.add_subplot(projection="3d")
    for k, (name, col, centers) in enumerate(classes):
        y = background + impulse_signature(p, centers, width=35)
        ribbon(ax, p[::2], k, y[::2], col, lw=1.0, alpha=0.3)
        ax.plot(p[::8], np.full(p[::8].size, k), background[::8], color=INK,
                lw=0.5, ls=(0, (2, 2)))
    ax.set_xlabel("Posisi titik dalam segmen")
    ax.set_zlabel("|SHAP| rata-rata")
    style(ax, elev=26, azim=-64, zoom=0.82)
    ax.set_yticks(range(4))
    ax.set_yticklabels([c[0] for c in classes], fontsize=6.4)
    legend_below(fig, [
        Line2D([], [], c=INK, lw=0.6, ls=(0, (2, 2)), label="Pola latar, sama di semua kelas"),
        Line2D([], [], c=ACC, lw=1.2, label="Puncak khas kelas, berbentuk impuls")], ncol=2)
    save(fig, "fsm_classes.png")


# ---------------------------------------------------------------- prognosis

def fig_hi():
    T, F = 220, 36
    t = np.arange(T)
    onset = rng.uniform(0.5, 0.85, F) * T
    rate = rng.uniform(14, 30, F)
    Z = np.zeros((F, T))
    for j in range(F):
        g = np.where(t > onset[j], np.expm1((t - onset[j]) / rate[j]), 0)
        Z[j] = 0.06 * rng.normal(size=T) + g
    Z = (Z - Z.min(1, keepdims=True)) / np.ptp(Z, 1, keepdims=True)
    TT, FF = np.meshgrid(t, np.arange(1, F + 1))
    fig = plt.figure(figsize=(5.4, 3.2))
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(TT, FF, Z, cmap=CMAP2, lw=0, rstride=1, cstride=2, alpha=0.95)
    ax.plot(t, np.full(T, F + 2.5), 1 - t / (T - 1), color=RED, lw=1.4)
    ax.set_xlabel("Akuisisi ke-")
    ax.set_ylabel("36 " + it("feature") + " HI")
    ax.set_zlabel("Nilai setelah " + it("normalization"))
    style(ax, elev=24, azim=-55)
    legend_below(fig, [
        Patch(color=ORG, alpha=0.8, label="Nilai " + it("feature") + " HI per akuisisi"),
        Line2D([], [], c=RED, lw=1.4, label="Target fraksi RUL, turun dari 1 ke 0")], ncol=2)
    save(fig, "hi_surface.png")


def fig_cost():
    L = np.array([64, 128, 256, 512, 1024])
    trans = (L / 64) ** 2
    mamba = L / 64
    fig = plt.figure(figsize=(4.8, 3.2))
    ax = fig.add_subplot(projection="3d")
    for i in range(L.size):
        ax.bar3d(i, 1.3, 0, 0.55, 0.55, trans[i], color=ORG, alpha=0.9, shade=True)
        ax.bar3d(i, 0, 0, 0.55, 0.55, mamba[i], color=ACC, alpha=0.95, shade=True)
    style(ax, elev=20, azim=-62, zoom=0.78)
    ax.set_xticks(np.arange(L.size) + 0.27)
    ax.set_xticklabels([f"{v:,}".replace(",", ".") for v in L], fontsize=6.2)
    ax.set_yticks([0.27, 1.57])
    ax.set_yticklabels(["Mamba", "Transformer"], fontsize=6.6)
    ax.set_xlabel(it("Sequence") + " " + it("length"))
    ax.set_zlabel("Biaya relatif")
    save(fig, "cost_transformer_mamba.png")


def fig_fusion():
    t = np.linspace(0, 63, 260)
    hA = 0.9 - 0.35 * (t / 63) ** 1.6 + 0.03 * np.sin(t / 3)
    hB = 0.9 - 0.32 * (t / 63) ** 1.4 + 0.09 * np.sin(t / 1.3) * (t / 63)
    g = 1 / (1 + np.exp(-0.9 * np.sin(t / 9) - 0.12))
    out = g * hA + (1 - g) * hB
    base = 0.45
    fig = plt.figure(figsize=(5.6, 3.3))
    ax = fig.add_subplot(projection="3d")
    ribbon(ax, t, 0, hA, ACC, alpha=0.18, base=base)
    ribbon(ax, t, 1, hB, GRN, alpha=0.18, base=base)
    for i in range(t.size - 1):
        ax.add_collection3d(Poly3DCollection(
            [[(t[i], 1.7, base), (t[i + 1], 1.7, base), (t[i + 1], 2.3, base), (t[i], 2.3, base)]],
            facecolor=CMAP2(g[i]), edgecolor="none"))
    ribbon(ax, t, 3.0, out, RED, lw=1.4, alpha=0.2, base=base)
    ax.set_xlabel(it("Time") + " " + it("step") + " dalam " + it("window"))
    ax.set_zlabel(it("Output"))
    ax.set_zlim(base, 0.95)
    ax.set_ylim(-0.2, 3.2)
    style(ax, elev=24, azim=-66)
    ax.set_yticks([])
    legend_below(fig, [
        Line2D([], [], c=ACC, label="Cabang Mamba"),
        Line2D([], [], c=GRN, label="Cabang mLSTM"),
        Patch(color=ORG, alpha=0.7, label=it("Fusion gate") + " g (warna = " + it("weight") + ")"),
        Line2D([], [], c=RED, lw=1.4, label="Hasil fusi")], ncol=2)
    save(fig, "gated_fusion.png")


def fig_nbeats():
    t = np.linspace(0, 1, 300)
    trend = 1 - t ** 1.7
    wear = 0.07 * t ** 1.5 * np.sin(2 * np.pi * 14 * t) + 0.04 * t * np.sin(2 * np.pi * 23 * t)
    shock = -0.14 * np.exp(-((t - 0.62) / 0.025) ** 2) * np.cos(2 * np.pi * 60 * (t - 0.62)) \
        - 0.1 * np.exp(-((t - 0.86) / 0.02) ** 2) * np.cos(2 * np.pi * 70 * (t - 0.86))
    total = trend + wear + shock
    x = t * 100
    fig = plt.figure(figsize=(5.6, 3.3))
    ax = fig.add_subplot(projection="3d")
    ribbon(ax, x, 0, trend, GRY, alpha=0.2)
    ribbon(ax, x, 1, wear, GRN, alpha=0.25)
    ribbon(ax, x, 2, shock, ORG, alpha=0.25)
    ribbon(ax, x, 3.3, total, ACC, lw=1.4, alpha=0.25)
    ax.set_xlabel("Persentase umur (%)")
    ax.set_zlabel("Kontribusi")
    style(ax, elev=24, azim=-64)
    ax.set_yticks([])
    legend_below(fig, [
        Line2D([], [], c=GRY, label="Tren (Bernstein)"),
        Line2D([], [], c=GRN, label="Keausan (basis BPFx)"),
        Line2D([], [], c=ORG, label="Kejutan (Gabor)"),
        Line2D([], [], c=ACC, lw=1.4, label="Jumlah = prediksi RUL")], ncol=2)
    save(fig, "nbeats_decomposition.png")


def fig_tcn():
    T, F = 16, 36
    gate = np.full(F, 0.04)
    active = [3, 9, 10, 21, 30]
    gate[active] = rng.uniform(0.8, 1.0, len(active))
    fig = plt.figure(figsize=(5.6, 3.5))
    ax = fig.add_subplot(projection="3d")
    for f in range(F):
        for k in range(T):
            v = gate[f] * rng.uniform(0.7, 1.0)
            ax.add_collection3d(Poly3DCollection(
                [[(k, f, 0), (k + 0.9, f, 0), (k + 0.9, f + 0.9, 0), (k, f + 0.9, 0)]],
                facecolor=CMAP2(v), edgecolor="none"))
    ymid = F / 2
    dil = [1, 2, 4, 8]
    for lvl in range(1, 5):
        ax.scatter(np.arange(T) + 0.45, np.full(T, ymid), np.full(T, lvl * 4.0),
                   s=6, c=GRY, depthshade=False)
        ax.text(-0.6, ymid, lvl * 4.0, it("dilation") + f" {dil[lvl - 1]}", fontsize=6.4,
                color=ACC, ha="right")
    segs = []
    frontier = {T - 1}
    for lvl in range(4, 0, -1):
        d = dil[lvl - 1]
        nxt = set()
        for k in frontier:
            for src in (k, k - d):
                if src >= 0:
                    segs.append([(k + 0.45, ymid, lvl * 4.0), (src + 0.45, ymid, (lvl - 1) * 4.0)])
                    nxt.add(src)
        frontier = nxt
    ax.add_collection3d(Line3DCollection(segs, colors=ACC, linewidths=0.7))
    ax.scatter([T - 0.55], [ymid], [16], s=22, c=RED, depthshade=False)
    ax.set_xlabel(it("Time") + " " + it("step"))
    ax.set_ylabel("36 " + it("feature") + " HI")
    ax.set_xlim(0, T)
    ax.set_ylim(0, F)
    ax.set_zlim(0, 17)
    style(ax, elev=20, azim=-60)
    ax.set_zticks([])
    legend_below(fig, [
        Patch(color=ORG, label=it("Feature") + " yang dibuka " + it("sparse gate")),
        Patch(color="#e8f0f8", label=it("Feature") + " yang ditutup"),
        Line2D([], [], c=ACC, label="Jalur " + it("receptive field")),
        Line2D([], [], marker="o", ls="", c=RED, ms=4, label=it("Output") + " terakhir")], ncol=2)
    save(fig, "tcn_dilation.png")


def fig_quantile():
    times = np.array([20, 60, 100, 140, 180, 210])
    T = 230
    yy = np.linspace(0, 1, 300)
    fig = plt.figure(figsize=(5.4, 3.3))
    ax = fig.add_subplot(projection="3d")
    tt = np.linspace(0, T, 200)
    mu = 1 - tt / T
    sd = 0.04 + 0.13 * (1 - tt / T)
    lo, hi = np.clip(mu - 1.645 * sd, 0, 1), np.clip(mu + 1.645 * sd, 0, 1)
    ax.add_collection3d(Poly3DCollection(
        [list(zip(tt, lo, np.zeros_like(tt))) + list(zip(tt[::-1], hi[::-1], np.zeros_like(tt)))],
        facecolor=ACC2, alpha=0.25, edgecolor="none"))
    ax.plot(tt, mu, 0, color=ACC, lw=1.3)
    for t0 in times:
        m, s = 1 - t0 / T, 0.04 + 0.13 * (1 - t0 / T)
        dens = np.exp(-0.5 * ((yy - m) / s) ** 2) * np.sqrt(0.04 / s)
        verts = [list(zip(np.full_like(yy, t0), yy, dens)) + [(t0, 1, 0), (t0, 0, 0)]]
        ax.add_collection3d(Poly3DCollection(verts, facecolor=ORG, alpha=0.35,
                                             edgecolor=ORG, linewidths=0.6))
    ax.set_xlabel("Akuisisi ke-")
    ax.set_ylabel("Fraksi RUL")
    ax.set_zlabel("Keyakinan model")
    ax.set_xlim(0, T)
    ax.set_ylim(0, 1)
    ax.set_zlim(0, 1)
    style(ax, elev=26, azim=-58)
    legend_below(fig, [
        Line2D([], [], c=ACC, lw=1.3, label="P50 (nilai tengah)"),
        Patch(color=ACC2, alpha=0.35, label=it("Prediction") + " " + it("interval") + " P5 sampai P95"),
        Patch(color=ORG, alpha=0.5, label="Sebaran perkiraan")], ncol=3)
    save(fig, "quantile_band.png")


def fig_sae():
    S, W = 6, 128
    fig = plt.figure(figsize=(5.9, 2.9))
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    H = np.abs(rng.normal(0.5, 0.25, (S, W)))
    xs, ys = np.meshgrid(np.arange(W), np.arange(S))
    ax1.bar3d(xs.ravel(), ys.ravel() * 1.6, 0, 0.8, 0.8, H.ravel(),
              color=ACC2, shade=True, alpha=0.95)
    ax1.set_title(it("Hidden state") + ": 128 dimensi,\nsemua aktif", pad=0)
    ax1.set_xlabel("Dimensi", labelpad=-10)
    ax1.set_ylabel(it("Sample"), labelpad=-10)
    ax1.set_zlim(0, 1.4)
    style(ax1, elev=26, azim=-60, ticks=False, zoom=0.8)

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    per = 7  # about 51/1024 of a 128-slot slice
    for s in range(S):
        idx = rng.choice(W, per, replace=False)
        if s in (1, 2, 4):
            idx[0] = 40  # one feature that keeps firing, e.g. a BPFI-like feature
        val = rng.uniform(0.4, 1.3, per)
        cols = [ORG if i == 40 else ACC for i in idx]
        ax2.bar3d(idx, np.full(per, s * 1.6), 0, 0.8, 0.8, val, color=cols, shade=True)
    ax2.set_title("SAE: potongan 128 dari 1.024 " + it("feature") + ",\nsekitar 5% aktif", pad=0)
    ax2.set_xlabel(it("Feature") + " SAE", labelpad=-10)
    ax2.set_ylabel(it("Sample"), labelpad=-10)
    ax2.set_xlim(0, W)
    ax2.set_ylim(0, S * 1.6)
    ax2.set_zlim(0, 1.4)
    style(ax2, elev=26, azim=-60, ticks=False, zoom=0.8)
    fig.subplots_adjust(wspace=0.0, left=0, right=1)
    legend_below(fig, [Patch(color=ORG, label="Satu " + it("feature") +
                             " yang sering aktif, kandidat konsep fisik")], ncol=1)
    save(fig, "sae_sparse.png")


def fig_hitrate():
    phm = json.load(open(BPFX / "phm2012_bpfx_results.json"))["hit_rate"]
    xj = json.load(open(BPFX / "xjtusy_bpfx_results.json"))["hit_rate"]
    keys = ["BPFI", "BPFO", "BSF", "FTF"]
    rows = [("PHM2012", [phm[k] * 100 for k in keys], ACC),
            ("XJTU-SY", [xj[k] * 100 for k in keys], GRN),
            ("Kontrol Xavier", [0] * 4, GRY),
            ("Kontrol Gaussian", [0] * 4, GRY)]
    fig = plt.figure(figsize=(5.0, 3.4))
    ax = fig.add_subplot(projection="3d")
    for j, (name, vals, col) in enumerate(rows):
        for i, v in enumerate(vals):
            h = max(v, 0.03)
            ax.bar3d(i * 1.2, j * 2.0, 0, 0.5, 0.5, h, color=col if v > 0 else "#d0d6df",
                     alpha=0.92, shade=True)
            if v > 0:
                ax.text(i * 1.2 + 0.05, j * 2.0 + 0.1, h + 0.12, f"{v:.1f}".replace(".", ","),
                        fontsize=6.6, color=INK, weight="bold")
    style(ax, elev=24, azim=-30, zoom=0.78)
    ax.set_xticks(np.arange(4) * 1.2 + 0.25)
    ax.set_xticklabels(keys, fontsize=6.6)
    ax.set_yticks(np.arange(4) * 2.0 + 0.25)
    ax.set_yticklabels([r[0] for r in rows], fontsize=6.2)
    ax.set_zlabel(it("Hit") + "-" + it("rate") + " (%)")
    ax.set_zlim(0, 2.6)
    save(fig, "sae_bpfx_hitrate.png")


# ---------------------------------------------------------------- system

def fig_tiers():
    from mpl_toolkits.mplot3d import proj3d

    fig = plt.figure(figsize=(5.8, 3.4))
    ax = fig.add_axes([0.0, 0.0, 0.58, 1.0], projection="3d")
    tiers = [
        (0.0, "#c9d9ea", "Tier 1 · " + it("Edge") + ", SKF IMx-8", "SVM atau LR + SHAP", "ada anomali?"),
        (1.6, "#9bbad8", "Tier 2 · " + it("Gateway") + " pabrik", "WDCNN + FSM", "apa yang rusak?"),
        (3.2, "#5b8ec2", "Tier 3 · " + it("Cloud"), it("Backbone") + " RUL + SAE-BPFx", "kapan bertindak?"),
    ]
    for z, col, *_ in tiers:
        cuboid(ax, 0, 0, z, 6, 4, 0.35, col, alpha=0.95)
    for z in (0.4, 2.0):
        ax.quiver(3, 2, z, 0, 0, 1.15, color=RED, lw=1.2, arrow_length_ratio=0.25)
    cuboid(ax, 2.6, 1.6, -1.4, 0.8, 0.8, 0.8, GRY)
    ax.quiver(3, 2, -0.55, 0, 0, 0.5, color=RED, lw=1.2, arrow_length_ratio=0.3)
    cuboid(ax, -3.2, 1.2, 3.1, 1.4, 1.4, 0.6, ORG)
    ax.plot([-1.8, 0], [1.9, 1.9], [3.4, 3.4], color=ORG, lw=1.2)
    ax.set_xlim(-3.5, 6.2)
    ax.set_ylim(0, 4)
    ax.set_zlim(-1.5, 4.3)
    ax.set_box_aspect((9.7, 4, 5.8), zoom=1.25)
    ax.set_axis_off()
    ax.view_init(16, -80)
    fig.canvas.draw()

    def to_fig(x, y, z):
        x2, y2, _ = proj3d.proj_transform(x, y, z, ax.get_proj())
        return fig.transFigure.inverted().transform(ax.transData.transform((x2, y2)))

    for z, _, title, model, q in tiers:
        px, py = to_fig(6, 0, z + 0.17)
        fig.text(0.6, py, title + "\n" + model, fontsize=7.2, va="bottom", color=INK)
        fig.text(0.6, py - 0.01, q, fontsize=7.2, va="top", color=RED)
        fig.add_artist(Line2D([px + 0.01, 0.59], [py, py], transform=fig.transFigure,
                              color=GRY, lw=0.5, ls=":"))
    px, py = to_fig(3.4, 1.6, -1.2)
    py -= 0.05
    fig.text(0.6, py, "Sensor vibrasi", fontsize=7.2, va="center", color=INK)
    fig.add_artist(Line2D([px + 0.01, 0.59], [py, py], transform=fig.transFigure,
                          color=GRY, lw=0.5, ls=":"))
    cx, cy = to_fig(-2.5, 1.9, 3.8)
    fig.text(cx, cy + 0.04, "CMMS", fontsize=7.5, color=ORG, weight="bold", ha="center")
    cx, cy = to_fig(-2.5, 1.9, 3.0)
    fig.text(cx, cy - 0.03, it("work") + " " + it("order"), fontsize=6.8, color=ORG, ha="center", va="top")
    save(fig, "three_tier.png")

if __name__ == "__main__":
    fig_svm()
    fig_lr()
    fig_trees()
    fig_wdcnn()
    fig_fsm_waterfall()
    fig_fsm_classes()
    fig_hi()
    fig_cost()
    fig_fusion()
    fig_nbeats()
    fig_tcn()
    fig_quantile()
    fig_sae()
    fig_hitrate()
    fig_tiers()
