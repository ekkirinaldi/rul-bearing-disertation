"""Figures for the four questions of cerita-algoritma.md.

Each algorithm in the booklet answers four questions: which data it was first
built for, why it is used for diagnosis or prognosis, why it still works on
bearing data, and why it is combined with something else. The figures here
support those answers.

Figures marked REAL read numbers printed in the V23 manuscript (Tabel IV.1,
IV.2, IV.5, IV.6, V.1, V.3, V.4, V.5, V.7). All others are simulations on
synthetic data that show how something works, not what the research found.

Run from anywhere:  python3 make_story_figures.py
"""
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from scipy.ndimage import gaussian_filter, maximum_filter1d, sobel
from scipy.stats import kurtosis

from make_figures import (ACC, ACC2, CMAP, CMAP2, GRN, GRY, INK, ORG, RED,
                          Line2D, Patch, comma, it, plt, save)

rng = np.random.default_rng(23)
SOFT = "#e8f0f8"
LINE = "#9aa3b2"


def num(x, d=2):
    return f"{x:.{d}f}".replace(".", ",")


def flat(ax, grid=True, fmt="xy"):
    """Plain axes; `fmt` names the axes that carry numbers (decimal comma)."""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(LINE)
        ax.spines[s].set_linewidth(0.6)
    ax.tick_params(labelsize=6.4, length=2, color=LINE)
    if "x" in fmt:
        ax.xaxis.set_major_formatter(comma)
    if "y" in fmt:
        ax.yaxis.set_major_formatter(comma)
    if grid:
        ax.grid(color="#e8ecf2", lw=0.5)
        ax.set_axisbelow(True)


def bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#d5dbe3")
        s.set_linewidth(0.6)


def chip(ax, x, y, w, h, text, fc=SOFT, ec=ACC2, fs=6.6, color=INK, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.06",
                                fc=fc, ec=ec, lw=0.7))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color=color, weight=weight)


def arrow(ax, p0, p1, color=GRY, lw=0.9):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=7,
                                 color=color, lw=lw, shrinkA=0, shrinkB=0))


# ------------------------------------------------------------- synthetic signals

def impulse_train(n, period, amp=1.0, decay=0.035, freq=0.31, jitter=0, mod=None, phase=0):
    """Decaying resonance bursts every `period` points, as a defect produces."""
    x = np.zeros(n)
    t = np.arange(120)
    burst = np.exp(-decay * t) * np.sin(2 * np.pi * freq * t)
    pos = phase
    k = 0
    while pos < n:
        a = amp * (mod(k) if mod else 1.0)
        end = min(n, int(pos) + t.size)
        x[int(pos):end] += a * burst[: end - int(pos)]
        pos += period + (rng.integers(-jitter, jitter + 1) if jitter else 0)
        k += 1
    return x


def bearing_signal(kind, n=2048):
    noise = rng.normal(0, 0.07, n)
    if kind == "Normal":
        return noise + 0.03 * np.sin(2 * np.pi * np.arange(n) / 160)
    if kind == "Outer race":
        return noise + impulse_train(n, 450, amp=0.62, phase=rng.integers(0, 300))
    if kind == "Inner race":
        return noise * 1.3 + impulse_train(
            n, 300, amp=0.52, phase=rng.integers(0, 200),
            mod=lambda k: 0.55 + 0.45 * np.cos(2 * np.pi * k / 5))
    return noise * 1.25 + impulse_train(n, 520, amp=0.17, jitter=120,
                                        phase=rng.integers(0, 300))


def digit_image():
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new("L", (56, 56), 0)
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 46)
    ImageDraw.Draw(im).text((14, 0), "5", fill=255, font=font)
    a = np.asarray(im.resize((28, 28), Image.BILINEAR), float) / 255
    return gaussian_filter(a, 0.6) + rng.normal(0, 0.03, (28, 28))


# ------------------------------------------------------------- 1 origin data

def fig_gallery():
    fig, axs = plt.subplots(2, 4, figsize=(5.9, 3.25))
    fig.subplots_adjust(wspace=0.16, hspace=0.62, left=0.02, right=0.98, top=0.92, bottom=0.1)

    def head(ax, title, who):
        ax.set_title(title, fontsize=7.4, loc="left", color=INK, pad=3, weight="bold")
        ax.text(0, -0.09, who, transform=ax.transAxes, fontsize=6.3, color=ACC, va="top")
        bare(ax)

    ax = axs[0, 0]                                   # table
    head(ax, "Tabel angka", "SVM, LR, DT, RF, XGBoost")
    ax.set_xlim(0, 4); ax.set_ylim(0, 5)
    cols = ["usia", "kadar", "skor", "kelas"]
    for j, c in enumerate(cols):
        ax.add_patch(Rectangle((j, 4), 1, 1, fc=ACC, ec="white", lw=0.6))
        ax.text(j + 0.5, 4.5, c, ha="center", va="center", fontsize=5.8, color="white")
    vals = [["52", "1,8", "0,31", "A"], ["47", "2,6", "0,72", "B"],
            ["63", "1,1", "0,18", "A"], ["38", "3,0", "0,85", "B"]]
    for i, row in enumerate(vals):
        for j, v in enumerate(row):
            ax.add_patch(Rectangle((j, 3 - i), 1, 1, fc="#f6f8fb" if i % 2 else "white",
                                   ec="#d5dbe3", lw=0.5))
            ax.text(j + 0.5, 3.5 - i, v, ha="center", va="center", fontsize=6,
                    color=ORG if j == 3 else INK)

    ax = axs[0, 1]                                   # image
    head(ax, "Citra", "CNN, ResNet, Grad-CAM")
    ax.imshow(digit_image(), cmap="gray_r", interpolation="nearest")

    ax = axs[0, 2]                                   # sentence
    head(ax, "Kalimat", "Transformer, Mamba, xLSTM, SAE")
    ax.set_xlim(0, 4.2); ax.set_ylim(0, 3)
    for j, w in enumerate(["Das", "Lager", "ist", "heiß"]):
        chip(ax, 0.1 + j, 1.95, 0.9, 0.6, w, fs=6.2)
    for j, w in enumerate(["The", "bearing", "is", "hot"]):
        chip(ax, 0.1 + j, 0.45, 0.9, 0.6, w, fc="#fdf3e3", ec=ORG, fs=6.2)
    arrow(ax, (2.1, 1.85), (2.1, 1.15))

    ax = axs[0, 3]                                   # DNA
    head(ax, "DNA", "Mamba")
    ax.set_xlim(0, 9); ax.set_ylim(0, 4)
    colors = {"A": ACC, "C": ORG, "G": GRN, "T": RED}
    seq = rng.choice(list("ACGT"), (3, 9))
    for i in range(3):
        for j in range(9):
            ax.add_patch(Rectangle((j + 0.06, 2.9 - i * 1.15), 0.88, 0.88,
                                   fc=colors[seq[i, j]], ec="none", alpha=0.9))
            ax.text(j + 0.5, 3.34 - i * 1.15, seq[i, j], ha="center", va="center",
                    fontsize=5.6, color="white", weight="bold")

    ax = axs[1, 0]                                   # audio
    head(ax, "Audio", "Mamba, xLSTM")
    t = np.linspace(0, 1, 1200)
    env = np.exp(-((t - 0.3) / 0.12) ** 2) + 0.7 * np.exp(-((t - 0.72) / 0.1) ** 2)
    ax.plot(t, env * np.sin(2 * np.pi * 70 * t) * (1 + 0.3 * np.sin(2 * np.pi * 9 * t))
            + rng.normal(0, 0.02, t.size), color=ACC, lw=0.4)

    ax = axs[1, 1]                                   # economic series
    head(ax, "Deret waktu ekonomi", "N-BEATS, ARIMA")
    m = np.arange(84)
    ax.plot(m, 10 + 0.09 * m + 1.6 * np.sin(2 * np.pi * m / 12) + rng.normal(0, 0.35, m.size),
            color=ACC, lw=0.9)

    ax = axs[1, 2]                                   # ECG
    head(ax, "EKG", it("attribution") + " " + it("map") + " pada sinyal")
    t = np.linspace(0, 3, 900)
    beat = lambda u: (0.12 * np.exp(-((u - 0.2) / 0.04) ** 2) - 0.15 * np.exp(-((u - 0.36) / 0.012) ** 2)
                      + 1.0 * np.exp(-((u - 0.4) / 0.014) ** 2) - 0.22 * np.exp(-((u - 0.44) / 0.014) ** 2)
                      + 0.25 * np.exp(-((u - 0.66) / 0.06) ** 2))
    ax.plot(t, beat(t % 1) + rng.normal(0, 0.008, t.size), color=RED, lw=0.8)

    ax = axs[1, 3]                                   # synthetic sequence
    head(ax, it("Sequence") + " sintetis", "LSTM, TCN")
    k = np.arange(22)
    v = rng.uniform(0.15, 0.55, k.size)
    v[1] = 0.95
    ax.vlines(k, 0, v, color=[ORG if i == 1 else "#b8c1cf" for i in k], lw=2.2)
    ax.text(21, 0.72, "?", fontsize=11, color=ORG, ha="center", weight="bold")
    ax.annotate("", xy=(20.4, 0.9), xytext=(1.6, 0.98),
                arrowprops=dict(arrowstyle="-|>", color=ORG, lw=0.8, connectionstyle="arc3,rad=-0.18"))
    ax.set_ylim(0, 1.25); ax.set_xlim(-1, 22.5)
    save(fig, "s_data_gallery.png")


# ------------------------------------------------------------- 2 three forms

def fig_three_forms():
    sig = bearing_signal("Outer race")
    fig = plt.figure(figsize=(5.9, 2.5))
    gs = GridSpec(1, 3, figure=fig, wspace=0.28, left=0.07, right=0.98, top=0.8, bottom=0.2)

    ax = fig.add_subplot(gs[0])
    names = ["mean", "sd", "rms", "kurtosis", "skewness", "crest", "form", "min", "max"]
    vals = np.array([0.02, 0.31, 0.31, 0.82, 0.12, 0.66, 0.45, 0.55, 0.6])
    ax.barh(np.arange(9)[::-1], vals, color=ACC2, height=0.62)
    ax.set_yticks(np.arange(9)[::-1]); ax.set_yticklabels(names, fontsize=6.2, style="italic")
    ax.set_xticks([]); flat(ax, grid=False, fmt="")
    ax.set_title("(a) Sembilan " + it("feature") + "\nper segmen", fontsize=7.4, loc="left", color=INK)
    ax.text(0, -0.1, "SVM, LR, DT, RF, XGBoost", transform=ax.transAxes, fontsize=6.4, color=ACC, va="top")

    ax = fig.add_subplot(gs[1])
    ax.plot(sig, color=ACC, lw=0.35)
    ax.axvspan(300, 364, color=ORG, alpha=0.35, lw=0)
    ax.set_yticks([]); ax.set_xticks([0, 1024, 2048]); flat(ax, grid=False)
    ax.set_title("(b) " + it("Raw signal") + "\n1 × 2.048 titik", fontsize=7.4, loc="left", color=INK)
    ax.text(0, -0.2, "WDCNN", transform=ax.transAxes, fontsize=6.4, color=ACC, va="top")

    ax = fig.add_subplot(gs[2])
    t = np.linspace(0, 1, 64)
    onset = rng.uniform(0.35, 0.9, 36)
    hi = 1 / (1 + np.exp(-(t[None, :] - onset[:, None]) * 14)) + rng.normal(0, 0.06, (36, 64))
    ax.imshow(hi, aspect="auto", cmap=CMAP, interpolation="nearest")
    ax.set_xticks([0, 63]); ax.set_xticklabels(["1", "64"], fontsize=6.2)
    ax.set_yticks([0, 35]); ax.set_yticklabels(["1", "36"], fontsize=6.2)
    ax.set_xlabel("rekaman", fontsize=6.6, labelpad=1); ax.set_ylabel(it("feature") + " HI", fontsize=6.6, labelpad=0)
    ax.set_title("(c) " + it("Window") + " 64 rekaman\n× 36 HI", fontsize=7.4, loc="left", color=INK)
    ax.text(0, -0.3, "tiga " + it("backbone") + " RUL", transform=ax.transAxes, fontsize=6.4, color=ACC, va="top")
    save(fig, "s_three_forms.png")


# ------------------------------------------------------------- 3 feature space

def fig_feature_space():
    kinds = ["Normal", "Inner race", "Outer race", "Ball"]
    cols = {"Normal": GRY, "Inner race": ACC, "Outer race": ORG, "Ball": GRN}
    fig = plt.figure(figsize=(5.9, 2.9))
    gs = GridSpec(4, 2, figure=fig, width_ratios=[1, 1.15], hspace=0.25, wspace=0.2,
                  left=0.03, right=0.98, top=0.95, bottom=0.14)
    for i, k in enumerate(kinds):
        ax = fig.add_subplot(gs[i, 0])
        s = bearing_signal(k)
        ax.plot(s, color=cols[k], lw=0.35)
        ax.set_ylim(-0.95, 0.95); bare(ax)
        for sp in ax.spines.values():
            sp.set_visible(False)
        label = k if k == "Normal" else it(k)
        ax.text(0.01, 0.97, label + ", kurtosis " + num(kurtosis(s, fisher=False), 1),
                transform=ax.transAxes, fontsize=6.4, va="top", color=INK)
    ax = fig.add_subplot(gs[:, 1])
    for k in kinds:
        pts = np.array([[np.sqrt(np.mean(s ** 2)), kurtosis(s, fisher=False)]
                        for s in (bearing_signal(k) for _ in range(45))])
        ax.scatter(pts[:, 0], pts[:, 1], s=7, color=cols[k], alpha=0.75, lw=0,
                   label=k if k == "Normal" else it(k))
    flat(ax)
    ax.set_xlabel("RMS (g)", fontsize=6.8); ax.set_ylabel("Kurtosis", fontsize=6.8)
    ax.legend(fontsize=6.2, frameon=False, loc="upper left", handletextpad=0.2, borderpad=0)
    save(fig, "s_feature_space.png")


# ------------------------------------------------------------- 4 kernel on image and signal

def fig_kernel():
    img = np.zeros((40, 40))
    img[8:30, 10:16] = 1; img[24:30, 10:30] = 1
    yy, xx = np.mgrid[:40, :40]
    img += ((yy - 12) ** 2 + (xx - 28) ** 2 < 30) * 0.8
    img = gaussian_filter(img, 0.7)
    edge = np.hypot(sobel(img, 0), sobel(img, 1))

    n = 2048
    burst_at = [420, 1310]
    sig = rng.normal(0, 0.07, n)
    t = np.arange(120)
    burst = np.exp(-0.035 * t) * np.sin(2 * np.pi * 0.31 * t)
    for b in burst_at:
        sig[b:b + 120] += 0.6 * burst
    kern = burst[:64]
    resp = maximum_filter1d(np.abs(np.correlate(sig, kern, "same")), 48)[::16]

    fig = plt.figure(figsize=(5.9, 2.75))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[0.55, 1.45], hspace=0.5, wspace=0.12,
                  left=0.02, right=0.98, top=0.9, bottom=0.08)
    ax = fig.add_subplot(gs[0, 0]); ax.imshow(img, cmap="gray_r"); bare(ax)
    ax.add_patch(Rectangle((7.5, 5.5), 6, 6, fc="none", ec=ORG, lw=1.3))
    ax.set_title("Citra, " + it("kernel") + " 3 × 3", fontsize=7.2, loc="left", color=INK, pad=3)
    ax = fig.add_subplot(gs[1, 0]); ax.imshow(edge, cmap=CMAP); bare(ax)
    ax.set_title("Hasil: tepi objek", fontsize=7.2, loc="left", color=INK, pad=3)

    ax = fig.add_subplot(gs[0, 1]); ax.plot(sig, color=ACC, lw=0.4); bare(ax)
    for b in burst_at:
        ax.axvspan(b, b + 64, color=ORG, alpha=0.3, lw=0)
    ax.set_xlim(0, n)
    ax.set_title(it("Raw signal") + ", " + it("kernel") + " 64 titik bergeser 16 titik",
                 fontsize=7.2, loc="left", color=INK, pad=3)
    ax = fig.add_subplot(gs[1, 1])
    ax.fill_between(np.arange(resp.size) * 16, resp, color=ACC2, lw=0)
    ax.set_xlim(0, n); bare(ax)
    ax.set_title("Hasil: letak impuls, di posisi mana pun impuls itu muncul",
                 fontsize=7.2, loc="left", color=INK, pad=3)
    save(fig, "s_kernel_image_signal.png")


# ------------------------------------------------------------- 5 diagnosis accuracy (REAL)

def fig_diag_accuracy():
    rows = [("Decision Tree", 92.40, GRN, "9 feature"), ("LR", 94.3, ACC2, "9 feature"),
            ("Random Forest", 95.8, GRN, "9 feature"), ("SVM-RBF", 96.4, ACC2, "9 feature"),
            ("XGBoost", 97.1, GRN, "9 feature"),
            ("WDCNN, pembagian acak", 99.7, ORG, "raw signal"),
            ("WDCNN, pembagian temporal", 99.87, ORG, "raw signal")]
    fig, ax = plt.subplots(figsize=(5.6, 2.5))
    fig.subplots_adjust(left=0.3, right=0.97, top=0.97, bottom=0.2)
    y = np.arange(len(rows))
    ax.barh(y, [r[1] - 90 for r in rows], left=90, color=[r[2] for r in rows], height=0.62)
    for i, (_, v, _, _) in enumerate(rows):
        ax.text(v + 0.12, i, num(v, 2 if v in (92.40, 99.87) else 1) + "%", va="center",
                fontsize=6.8, color=INK)
    labels = [it("Decision Tree"), "LR", it("Random Forest"), "SVM-RBF", "XGBoost",
              "WDCNN, pembagian acak", "WDCNN, pembagian temporal"]
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=6.8)
    ax.set_xlim(90, 101.3); ax.set_xlabel("Akurasi uji pada sepuluh kelas CWRU (%)", fontsize=6.8)
    flat(ax, fmt="x"); ax.grid(axis="y", visible=False)
    ax.legend(handles=[Patch(color=ACC2, label="model berbasis " + it("kernel") + " dan linear"),
                       Patch(color=GRN, label="algoritma berbasis " + it("tree")),
                       Patch(color=ORG, label="CNN pada " + it("raw signal"))],
              fontsize=6.2, frameon=False, loc="lower right", borderpad=0.2)
    save(fig, "s_diag_accuracy.png")


# ------------------------------------------------------------- 6 saliency on image and signal

def fig_saliency():
    img = digit_image()
    heat = gaussian_filter((img > 0.45).astype(float), 2.2)
    n = 2048
    sig = bearing_signal("Outer race")
    env = gaussian_filter(np.abs(sig), 14)
    attr = np.clip((env - env.mean()) / env.max(), 0, None)
    fig = plt.figure(figsize=(5.9, 1.95))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[0.42, 1.58], height_ratios=[1, 0.34],
                  hspace=0.12, wspace=0.1, left=0.02, right=0.98, top=0.86, bottom=0.05)
    ax = fig.add_subplot(gs[:, 0])
    ax.imshow(img, cmap="gray_r"); ax.imshow(heat, cmap=CMAP2, alpha=0.55); bare(ax)
    ax.set_title("Citra: piksel yang menentukan", fontsize=7.0, loc="left", color=INK, pad=3)
    ax = fig.add_subplot(gs[0, 1]); ax.plot(sig, color=ACC, lw=0.4); ax.set_xlim(0, n); bare(ax)
    ax.set_title(it("Raw signal") + ": titik sinyal yang menentukan", fontsize=7.0, loc="left",
                 color=INK, pad=3)
    ax = fig.add_subplot(gs[1, 1])
    ax.imshow(attr[None, :], aspect="auto", cmap=CMAP2, extent=(0, n, 0, 1)); bare(ax)
    ax.text(8, 0.5, it("attribution"), fontsize=6.2, va="center", color=INK)
    save(fig, "s_saliency_pair.png")


# ------------------------------------------------------------- 7 sentence and HI window

def fig_sequence_pair():
    fig, ax = plt.subplots(figsize=(5.9, 2.6))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    ax.set_xlim(0, 12); ax.set_ylim(0, 6.2); ax.axis("off")

    def column(x, y, vals, cmap):
        for i, v in enumerate(vals):
            ax.add_patch(Rectangle((x, y - i * 0.2), 0.5, 0.2, fc=cmap(v), ec="white", lw=0.4))

    words = ["The", "bearing", "is", "running", "hot"]
    for j, w in enumerate(words):
        x = 0.4 + j * 1.25
        chip(ax, x, 5.25, 1.05, 0.5, w, fs=6.6)
        arrow(ax, (x + 0.52, 5.2), (x + 0.52, 4.72))
        column(x + 0.27, 4.45, rng.uniform(0.05, 1, 6), CMAP)
    ax.text(7.0, 5.5, "Kalimat", fontsize=7.6, weight="bold", color=INK, va="center")
    ax.text(7.0, 4.75, "Setiap kata menjadi satu vektor.\nModel membaca urutan vektor itu\ndan menebak kata berikutnya.",
            fontsize=6.6, color=INK, va="center", linespacing=1.25)

    t = np.linspace(0, 1, 160)
    for j in range(5):
        x = 0.4 + j * 1.25
        ax.add_patch(FancyBboxPatch((x, 2.1), 1.05, 0.55, boxstyle="round,pad=0,rounding_size=0.06",
                                    fc="#fdf3e3", ec=ORG, lw=0.7))
        wave = rng.normal(0, 0.05 + 0.03 * j, t.size) + (0.07 * j) * np.sin(2 * np.pi * 9 * t) * (t % 0.25 < 0.08)
        ax.plot(x + 0.06 + t * 0.93, 2.375 + np.clip(wave * 0.9, -0.24, 0.24), color=ORG, lw=0.4)
        ax.text(x + 0.52, 2.82, ["t − 4", "t − 3", "t − 2", "t − 1", "t"][j], fontsize=6.2,
                ha="center", color=GRY)
        arrow(ax, (x + 0.52, 2.05), (x + 0.52, 1.57))
        column(x + 0.27, 1.3, np.clip(rng.uniform(0.05, 0.5, 6) + 0.12 * j, 0, 1), CMAP2)
    ax.text(7.0, 2.6, "Riwayat " + it("bearing"), fontsize=7.6, weight="bold", color=INK, va="center")
    ax.text(7.0, 1.8, "Setiap rekaman menjadi satu vektor\nHI 36-D. Model membaca urutan vektor\nitu dan menaksir fraksi RUL.",
            fontsize=6.6, color=INK, va="center", linespacing=1.25)
    ax.plot([0.3, 11.7], [3.35, 3.35], color="#d5dbe3", lw=0.6)
    save(fig, "s_sequence_pair.png")


# ------------------------------------------------------------- 8 selective state

def fig_selective():
    n = 400
    t = np.arange(n)
    trend = (np.clip(t - 250, 0, None) / 150) ** 1.6
    spikes = np.zeros(n)
    for p in (60, 130, 200):
        spikes[p:p + 6] = 0.9
    x = trend + spikes + rng.normal(0, 0.03, n)
    sel = np.where(spikes > 0, 0.02, np.where(t > 240, 0.35, 0.06))
    plain = np.zeros(n); state = np.zeros(n)
    for i in range(1, n):
        plain[i] = plain[i - 1] + 0.12 * (x[i] - plain[i - 1])
        state[i] = state[i - 1] + sel[i] * (x[i] - state[i - 1])
    fig, axs = plt.subplots(3, 1, figsize=(5.6, 2.9), sharex=True,
                            gridspec_kw=dict(height_ratios=[1, 0.55, 1], hspace=0.28))
    fig.subplots_adjust(left=0.1, right=0.98, top=0.97, bottom=0.13)
    axs[0].plot(t, x, color=GRY, lw=0.7)
    axs[0].set_ylabel(it("Input"), fontsize=6.8)
    axs[0].text(64, 1.02, "lonjakan sesaat", fontsize=6.2, color=INK)
    axs[0].text(300, 0.75, "degradasi", fontsize=6.2, color=INK, ha="right")
    axs[1].fill_between(t, sel, color=ORG, lw=0, alpha=0.8, step="mid")
    axs[1].set_ylabel("Δ", fontsize=6.8)
    axs[2].plot(t, plain, color=RED, lw=0.9, label=it("state") + " tanpa seleksi")
    axs[2].plot(t, state, color=ACC, lw=1.1, label=it("state") + " selektif")
    axs[2].set_ylabel(it("State"), fontsize=6.8); axs[2].set_xlabel("Rekaman", fontsize=6.8)
    axs[2].legend(fontsize=6.2, frameon=False, loc="upper left", borderpad=0)
    for a in axs:
        flat(a); a.set_yticks([])
    save(fig, "s_selective_state.png")


# ------------------------------------------------------------- 9 xLSTM gate and memory

def fig_xlstm():
    fig = plt.figure(figsize=(5.9, 2.2))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.25, 0.75, 0.75], wspace=0.25,
                  left=0.08, right=0.98, top=0.82, bottom=0.2)
    ax = fig.add_subplot(gs[0])
    z = np.linspace(-6, 4, 300)
    ax.plot(z, 1 / (1 + np.exp(-z)), color=RED, lw=1.1, label="sigmoid (LSTM)")
    ax.plot(z, np.exp(z), color=ACC, lw=1.1, label="eksponensial (xLSTM)")
    ax.axhspan(0.95, 1.0, color=RED, alpha=0.12, lw=0)
    ax.text(3.9, 0.55, "sigmoid jenuh di 1", fontsize=6.2, color=RED, ha="right")
    ax.set_ylim(0, 4); ax.set_xlim(-6, 4); flat(ax)
    ax.set_xlabel("Nilai sebelum " + it("gate"), fontsize=6.8); ax.set_ylabel("Nilai " + it("gate"), fontsize=6.8)
    ax.legend(fontsize=6.2, frameon=False, loc="upper left", borderpad=0)
    ax.set_title("(a) " + it("Gate"), fontsize=7.4, loc="left", color=INK)

    def grid(ax, rows, cols, title, sub):
        ax.set_xlim(0, 8); ax.set_ylim(-0.6, 8); ax.axis("off")
        vals = rng.uniform(0.1, 1, (rows, cols))
        top = 7 if rows > 1 else 4
        for i in range(rows):
            for j in range(cols):
                ax.add_patch(Rectangle((j, top - i), 0.92, 0.92, fc=CMAP(vals[i, j]), ec="none"))
        ax.set_title(title, fontsize=7.4, loc="left", color=INK)
        ax.text(0, top - rows + 0.6, sub, fontsize=6.4, color=INK, va="top")

    grid(fig.add_subplot(gs[1]), 1, 8, "(b) Memori LSTM", "vektor, d nilai")
    grid(fig.add_subplot(gs[2]), 8, 8, "(c) Memori mLSTM", "matriks, d × d nilai")
    save(fig, "s_xlstm_gate_memory.png")


# ------------------------------------------------------------- 10 parts and whole (REAL, Tabel V.7)

def fig_combine_parts():
    names = ["Mamba saja", "xLSTM saja", "Mamba + xLSTM"]
    cols = [ACC2, GRN, ORG]
    data = {"PHM2012": ([0.188, 0.223, 0.266], [0.550, 0.367, 0.095]),
            "XJTU-SY": ([0.256, 0.239, 0.231], [0.023, 0.153, 0.208])}
    fig, axs = plt.subplots(1, 2, figsize=(5.6, 2.35), sharey=True)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.86, bottom=0.22, wspace=0.08)
    for ax, (ds, (rmse, r2)) in zip(axs, data.items()):
        ax.bar(range(3), rmse, color=cols, width=0.62)
        best = int(np.argmin(rmse))
        for i, (v, r) in enumerate(zip(rmse, r2)):
            ax.text(i, v + 0.006, num(v, 3), ha="center", fontsize=6.8, color=INK,
                    weight="bold" if i == best else "normal")
            ax.text(i, 0.012, "R² " + num(r, 3), ha="center", fontsize=6.0, color="white")
        ax.set_xticks(range(3)); ax.set_xticklabels(names, fontsize=6.6)
        ax.set_title(ds, fontsize=7.6, loc="left", color=INK)
        ax.set_ylim(0, 0.31); flat(ax, fmt="y"); ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("RMSE, makin rendah makin baik", fontsize=6.8)
    save(fig, "s_combine_parts.png")


# ------------------------------------------------------------- 11 pre-screening (REAL, Tabel V.7)

def fig_prescreen():
    rows = [("N-BEATS-RUL", 0.180, 0.252, 0), ("Mamba-RUL (SSM saja)", 0.188, 0.256, 0),
            ("Baseline xLSTM-Transformer", 0.192, 0.258, 0), ("SparseGate-TCN-RUL", 0.217, 0.249, 1),
            ("PatchTST-RUL", 0.217, 0.252, 0), ("Vanilla xLSTM-RUL", 0.223, 0.239, 0),
            ("Diffusion-RUL", 0.240, 0.242, 0), ("N-BEATS-xLSTM-RUL", 0.248, 0.250, 1),
            ("Physics-N-BEATS-RUL", 0.254, 0.260, 0), ("Mamba-xLSTM-Net", 0.266, 0.231, 1),
            ("LiquidWave-RUL", 0.270, 0.258, 0), ("PhaseMoE-xLSTM-RUL", 0.280, 0.268, 0)]
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    fig.subplots_adjust(left=0.36, right=0.97, top=0.98, bottom=0.2)
    y = np.arange(len(rows))[::-1]
    for yi, (_, p, x, chosen) in zip(y, rows):
        ax.plot([p, x], [yi, yi], color="#d5dbe3", lw=1.2, zorder=1)
        ax.scatter(p, yi, s=22, color=ACC, zorder=2)
        ax.scatter(x, yi, s=22, color=ORG, marker="D", zorder=2)
        if chosen:
            ax.axhspan(yi - 0.42, yi + 0.42, color=SOFT, zorder=0, lw=0)
    flat(ax, fmt="x")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=6.6)
    for lab, r in zip(ax.get_yticklabels(), rows):
        if r[3]:
            lab.set_weight("bold"); lab.set_color(ACC)
    ax.set_xlabel("RMSE " + it("pre") + "-" + it("screening") + " (30 " + it("epoch") + ", satu " + it("seed") + ")", fontsize=6.8)
    ax.set_xlim(0.17, 0.29)
    ax.legend(handles=[Line2D([], [], marker="o", color=ACC, ls="", ms=4.5, label="PHM2012"),
                       Line2D([], [], marker="D", color=ORG, ls="", ms=4, label="XJTU-SY"),
                       Patch(color=SOFT, label=it("backbone") + " yang dipilih")],
              fontsize=6.2, frameon=False, loc="upper center", bbox_to_anchor=(0.36, -0.14), ncol=3)
    save(fig, "s_prescreen.png")


# ------------------------------------------------------------- 12 final backbones (REAL)

def fig_final_backbones():
    names = ["SparseGate-\nTCN-RUL", "N-BEATS-\nxLSTM-RUL", "Mamba-\nxLSTM-Net"]
    cols = [GRN, ACC2, ORG]
    phm = ([0.226, 0.269, 0.242], [0.030, 0.007, 0.020],
           [[0.184, 0.241, 0.252], [0.278, 0.264, 0.264], [0.217, 0.265, 0.246]])
    xj = ([0.216, 0.256, 0.213], [0.011, 0.010, 0.056])
    params = [249, 459, 898]
    fig, axs = plt.subplots(1, 3, figsize=(5.9, 2.4))
    fig.subplots_adjust(left=0.08, right=0.99, top=0.86, bottom=0.24, wspace=0.32)
    for ax, (mean, sd), title in ((axs[0], phm[:2], "RMSE PHM2012"), (axs[1], xj, "RMSE XJTU-SY")):
        ax.bar(range(3), mean, yerr=sd, color=cols, width=0.62,
               error_kw=dict(ecolor=INK, lw=0.8, capsize=2.5))
        for i, (m, s) in enumerate(zip(mean, sd)):
            ax.text(i, m + s + 0.016, num(m, 3), ha="center", fontsize=6.6, color=INK)
        ax.set_ylim(0, 0.35); ax.set_title(title, fontsize=7.4, loc="left", color=INK)
    for i, seeds in enumerate(phm[2]):
        axs[0].scatter([i - 0.18, i, i + 0.18], seeds, s=7, color="white", edgecolor=INK, lw=0.5, zorder=3)
    axs[2].bar(range(3), params, color=cols, width=0.62)
    for i, p in enumerate(params):
        axs[2].text(i, p + 18, f"{p} ribu", ha="center", fontsize=6.6, color=INK)
    axs[2].set_ylim(0, 1050); axs[2].set_title("Jumlah parameter", fontsize=7.4, loc="left", color=INK)
    for ax in axs:
        flat(ax, fmt="y"); ax.grid(axis="x", visible=False)
        ax.set_xticks(range(3)); ax.set_xticklabels(names, fontsize=5.9)
    save(fig, "s_final_backbones.png")


# ------------------------------------------------------------- 13 basis: economy and bearing

def fig_basis():
    fig, axs = plt.subplots(3, 2, figsize=(5.9, 2.9), sharex="col")
    fig.subplots_adjust(left=0.03, right=0.98, top=0.9, bottom=0.08, hspace=0.3, wspace=0.12)
    m = np.arange(96)
    trend = 10 + 0.08 * m; seas = 1.5 * np.sin(2 * np.pi * m / 12)
    axs[0, 0].plot(m, trend + seas + rng.normal(0, 0.25, m.size), color=INK, lw=0.8)
    axs[1, 0].plot(m, trend, color=ACC, lw=1.1)
    axs[2, 0].plot(m, seas, color=ORG, lw=1.0)
    for ax, lab in zip(axs[:, 0], ["deret penjualan bulanan", it("trend"), it("seasonality")]):
        ax.text(0.02, 0.93, lab, transform=ax.transAxes, fontsize=6.6, va="top", color=INK)
        ax.set_ylim(ax.get_ylim()[0], ax.get_ylim()[1] + 0.45 * np.ptp(ax.get_ylim()))
    t = np.linspace(0, 1, 300)
    tr = 1 - t
    wear = -0.10 * np.clip(t - 0.55, 0, None) / 0.45 * (1 + 0.25 * np.sin(2 * np.pi * 14 * t))
    shock = -0.12 * np.exp(-((t - 0.62) / 0.02) ** 2)
    axs[0, 1].plot(t, np.clip(tr + wear + shock, 0, 1), color=INK, lw=0.9)
    axs[1, 1].plot(t, tr, color=ACC, lw=1.1)
    axs[2, 1].plot(t, wear, color=ORG, lw=1.0)
    axs[2, 1].plot(t, shock, color=RED, lw=1.0)
    axs[2, 1].text(0.03, 0.42, it("wear") + ", pada frekuensi karakteristik", transform=axs[2, 1].transAxes,
                   fontsize=6.6, color=ORG)
    axs[2, 1].text(0.03, 0.14, it("shock") + ", dari " + it("wavelet") + " Gabor", transform=axs[2, 1].transAxes,
                   fontsize=6.6, color=RED)
    for ax, lab in zip(axs[:, 1], ["fraksi RUL", it("trend") + " (polinomial Bernstein)", ""]):
        ax.text(0.98, 0.9, lab, transform=ax.transAxes, fontsize=6.6, va="top", ha="right", color=INK)
        ax.margins(y=0.3)
    axs[0, 0].set_title("Peramalan ekonomi (N-BEATS asli)", fontsize=7.4, loc="left", color=INK)
    axs[0, 1].set_title("RUL " + it("bearing") + " (N-BEATS-xLSTM-RUL)", fontsize=7.4, loc="left", color=INK)
    for ax in axs.ravel():
        bare(ax)
    save(fig, "s_basis_origin.png")


# ------------------------------------------------------------- 14 BatchNorm trade-off (REAL, Tabel IV.5)

def fig_bn_tradeoff():
    pts = [("A: BatchNorm aktif", 99.73, 0.315, ACC), ("B: " + it("kernel") + " sempit", 98.93, 0.369, GRY),
           ("C: tanpa BatchNorm", 96.13, 0.735, ORG)]
    fig, ax = plt.subplots(figsize=(4.6, 2.5))
    fig.subplots_adjust(left=0.13, right=0.97, top=0.96, bottom=0.2)
    ax.annotate("", xy=(96.23, 0.72), xytext=(99.63, 0.33),
                arrowprops=dict(arrowstyle="-|>", color="#c2c9d6", lw=1.4, connectionstyle="arc3,rad=0.12"))
    for _, a, d, c in pts:
        ax.scatter(a, d, s=46, color=c, zorder=3)
    ax.text(99.6, 0.27, pts[0][0], fontsize=6.8, ha="right", color=INK)
    ax.text(98.85, 0.40, pts[1][0], fontsize=6.8, ha="right", color=INK)
    ax.text(96.3, 0.735, pts[2][0], fontsize=6.8, ha="left", va="center", color=INK)
    ax.text(96.3, 0.47, "akurasi turun 3,60 poin,\n" + it("discriminability") + " naik 133%", fontsize=6.6,
            color=GRY, ha="left")
    ax.set_xlim(95.5, 100.2); ax.set_ylim(0.2, 0.82)
    ax.set_xlabel("Akurasi (%)", fontsize=6.8); ax.set_ylabel(it("Discriminability") + " FSM", fontsize=6.8)
    flat(ax)
    save(fig, "s_bn_tradeoff.png")


# ------------------------------------------------------------- 15 what and when

def fig_what_when():
    d = np.linspace(0, 100, 500)
    rul = np.clip(1 - (d / 100) ** 1.15 + rng.normal(0, 0.012, d.size), 0, 1)
    d40 = d[np.argmax(rul < 0.40)]; d20 = d[np.argmax(rul < 0.20)]
    fig, axs = plt.subplots(3, 1, figsize=(5.8, 3.3), sharex=True,
                            gridspec_kw=dict(height_ratios=[0.42, 1.25, 0.75], hspace=0.38))
    fig.subplots_adjust(left=0.2, right=0.98, top=0.96, bottom=0.12)

    ax = axs[0]
    ax.axvspan(0, 46, color="#dfe5ee", lw=0); ax.axvspan(46, 100, color=ORG, alpha=0.75, lw=0)
    ax.text(23, 0.5, "Normal", ha="center", va="center", fontsize=6.8, color=INK)
    ax.text(73, 0.5, it("Outer race"), ha="center", va="center", fontsize=6.8, color="white")
    ax.set_yticks([]); ax.set_ylim(0, 1)
    ax.set_ylabel("Diagnosis\napa yang rusak", fontsize=6.6, rotation=0, ha="right", va="center")

    ax = axs[1]
    ax.axhspan(0.4, 1.05, color=GRN, alpha=0.10, lw=0); ax.axhspan(0.2, 0.4, color="#e0b33a", alpha=0.16, lw=0)
    ax.axhspan(0, 0.2, color=RED, alpha=0.13, lw=0)
    ax.plot(d, rul, color=ACC, lw=1.2)
    ax.text(1, 0.42, "40%", fontsize=6.2, color=INK, va="bottom"); ax.text(1, 0.22, "20%", fontsize=6.2, color=INK, va="bottom")
    ax.set_ylim(0, 1.05); ax.set_yticks([0, 0.5, 1])
    ax.set_ylabel("Prognosis\nfraksi RUL", fontsize=6.6, rotation=0, ha="right", va="center")

    ax = axs[2]
    ax.set_ylim(0, 2.2); ax.set_yticks([])
    ax.barh(1.5, 26, left=d40, height=0.5, color=ACC2)
    ax.text(d40 + 13, 1.5, it("lead time") + " " + it("spare part"), ha="center", va="center", fontsize=6.2, color="white")
    ax.barh(0.55, 6, left=d20 + 3, height=0.5, color=RED)
    ax.text(d40 - 1.5, 1.5, "verifikasi FSM,\npesan " + it("bearing"), ha="right", va="center", fontsize=6.2, color=INK)
    ax.text(d20 - 1.5, 0.55, it("work order") + ",\n" + it("planned shutdown"), ha="right", va="center", fontsize=6.2, color=INK)
    ax.set_ylabel("Keputusan", fontsize=6.6, rotation=0, ha="right", va="center")
    ax.set_xlabel("Hari operasi", fontsize=6.8)
    for a in axs:
        flat(a, grid=False); a.set_xlim(0, 100)
        for x in (d40, d20):
            a.axvline(x, color=GRY, lw=0.6, ls=":")
    save(fig, "s_what_when.png")


# ------------------------------------------------------------- 16 SAE in language and in bearing

def fig_sae_pair():
    fig = plt.figure(figsize=(5.9, 2.75))
    gs = GridSpec(2, 1, figure=fig, height_ratios=[0.5, 1], hspace=0.42,
                  left=0.09, right=0.98, top=0.92, bottom=0.15)
    ax = fig.add_subplot(gs[0]); ax.axis("off"); ax.set_xlim(0, 12); ax.set_ylim(0, 1.3)
    words = ["kapal", "melintas", "di bawah", "jembatan", "lalu", "kabut", "menutup", "jembatan", "itu"]
    act = [0.05, 0.0, 0.1, 1.0, 0.0, 0.05, 0.0, 0.95, 0.3]
    x = 0.0
    for w, a in zip(words, act):
        wd = 0.42 + 0.115 * len(w)
        ax.add_patch(FancyBboxPatch((x, 0.2), wd, 0.6, boxstyle="round,pad=0,rounding_size=0.05",
                                    fc=CMAP2(a), ec="#d5dbe3", lw=0.5))
        ax.text(x + wd / 2, 0.5, w, ha="center", va="center", fontsize=6.6,
                color="white" if a > 0.6 else INK)
        x += wd + 0.1
    ax.set_title("Model bahasa: satu " + it("feature") + " aktif pada satu konsep",
                 fontsize=7.4, loc="left", color=INK, pad=2)

    ax = fig.add_subplot(gs[1])
    n = 300; t = np.arange(n)
    bpfi = 0.01 + 0.09 * np.clip((t - 190) / 110, 0, None) ** 1.8 + np.abs(rng.normal(0, 0.004, n))
    feat = np.clip(0.42 * np.clip((t - 215) / 85, 0, None) ** 1.5 + rng.normal(0, 0.012, n), 0, None)
    feat[t < 205] = 0
    ax.plot(t, bpfi, color=ORG, lw=1.0, label="amplitudo BPFI pada " + it("envelope spectrum"))
    ax.set_ylabel("Amplitudo BPFI", fontsize=6.8, color=ORG)
    ax2 = ax.twinx()
    ax2.fill_between(t, feat, color=ACC, alpha=0.25, lw=0)
    ax2.plot(t, feat, color=ACC, lw=0.9, label="aktivasi satu " + it("feature") + " SAE")
    ax2.set_ylabel("Aktivasi " + it("feature"), fontsize=6.8, color=ACC)
    flat(ax); ax2.tick_params(labelsize=6.4, length=2, color=LINE); ax2.yaxis.set_major_formatter(comma)
    for sp in ("top", "left", "bottom"):
        ax2.spines[sp].set_visible(False)
    ax2.spines["right"].set_color(LINE); ax2.spines["right"].set_linewidth(0.6)
    ax.set_xlabel("Rekaman sepanjang umur " + it("bearing"), fontsize=6.8)
    ax.set_title("Model RUL: satu " + it("feature") + " mengikuti satu besaran fisika",
                 fontsize=7.4, loc="left", color=INK, pad=2)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=6.2, frameon=False, loc="upper left", borderpad=0)
    save(fig, "s_sae_pair.png")


if __name__ == "__main__":
    fig_gallery()
    fig_three_forms()
    fig_feature_space()
    fig_kernel()
    fig_diag_accuracy()
    fig_saliency()
    fig_sequence_pair()
    fig_selective()
    fig_xlstm()
    fig_combine_parts()
    fig_prescreen()
    fig_final_backbones()
    fig_basis()
    fig_bn_tradeoff()
    fig_what_when()
    fig_sae_pair()
