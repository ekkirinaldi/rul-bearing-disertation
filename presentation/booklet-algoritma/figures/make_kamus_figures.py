"""Figures for the picture glossary (Lampiran) of cerita-algoritma.md.

Every plot is a simulation on synthetic data that shows how a term from the
defence slides works. The two photo panels are assembled from figures that
already appear in the V23 manuscript (manuscript/assets/figures).

Run from anywhere:  python3 make_kamus_figures.py
"""
import numpy as np
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch
from scipy.signal import hilbert
from scipy.stats import kurtosis

from make_figures import (ACC, ACC2, CMAP, GRN, GRY, INK, ORG, RED, OUT, REPO,
                          Line2D, Patch, comma, it, legend_below, plt, save,
                          style)

rng = np.random.default_rng(11)
ASSETS = REPO / "manuscript/assets/figures"


def num(x, d=2):
    return f"{x:.{d}f}".replace(".", ",")


def flat(ax, grid=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#9aa3b2")
        ax.spines[s].set_linewidth(0.6)
    ax.tick_params(labelsize=6.4, length=2, color="#9aa3b2")
    ax.xaxis.set_major_formatter(comma)
    ax.yaxis.set_major_formatter(comma)
    if grid:
        ax.grid(color="#e8ecf2", lw=0.5)
        ax.set_axisbelow(True)


# ------------------------------------------------------------ maintenance

def fig_pf():
    t = np.linspace(0, 10, 400)
    cond = 100 - 92 * np.clip((t - 2.5) / 7.0, 0, None) ** 2.6
    fig, ax = plt.subplots(figsize=(4.8, 2.5))
    ax.plot(t, cond, color=ACC, lw=1.8)
    tp, tf = 4.0, 9.2
    cp, cf = np.interp(tp, t, cond), np.interp(tf, t, cond)
    ax.axvspan(tp, tf, color="#e8f0f8", zorder=0)
    ax.plot([tp], [cp], "o", color=ORG, ms=6, zorder=3)
    ax.plot([tf], [cf], "o", color=RED, ms=6, zorder=3)
    ax.annotate("P: kerusakan mulai\nterlihat pada vibrasi", (tp, cp), (tp - 3.3, cp - 34),
                fontsize=7, color=INK, arrowprops=dict(arrowstyle="-", color=GRY, lw=0.6))
    ax.annotate("F: komponen gagal\nberfungsi", (tf, cf), (tf - 2.9, cf + 6),
                fontsize=7, color=INK, arrowprops=dict(arrowstyle="-", color=GRY, lw=0.6))
    ax.annotate("", (tf, 108), (tp, 108),
                arrowprops=dict(arrowstyle="<->", color=ACC, lw=0.9))
    ax.text((tp + tf) / 2, 111, "Selang P-F: waktu untuk merencanakan perawatan",
            ha="center", fontsize=7, color=ACC)
    ax.set_ylim(0, 120)
    ax.set_xlim(0, 10)
    ax.set_yticks([0, 50, 100])
    ax.set_xticks([])
    ax.set_xlabel("Waktu operasi")
    ax.set_ylabel("Kondisi komponen (%)")
    flat(ax, grid=False)
    save(fig, "k_pf_curve.png")


def compose(names, out, height=520, gap=24):
    from PIL import Image
    ims = []
    for n in names:
        im = Image.open(ASSETS / n).convert("RGB")
        ims.append(im.resize((round(im.width * height / im.height), height)))
    w = sum(i.width for i in ims) + gap * (len(ims) - 1)
    canvas = Image.new("RGB", (w, height), "white")
    x = 0
    for im in ims:
        canvas.paste(im, (x, 0))
        x += im.width + gap
    canvas.save(OUT / out)
    print("wrote", out)


# ------------------------------------------------------------ signal

def fig_signal():
    fs, dur = 48_000, 1.0
    t = np.arange(int(fs * dur)) / fs
    bpfo, fres = 105.9, 3_200.0
    normal = 0.067 * rng.standard_normal(t.size)
    imp = np.zeros_like(t)
    for k in np.arange(0, dur, 1 / bpfo):
        tt = t - k - 0.0004 * rng.standard_normal()
        m = tt >= 0
        imp[m] += (0.9 + 0.2 * rng.random()) * np.exp(-tt[m] * 900) * np.sin(2 * np.pi * fres * tt[m])
    outer = imp + 0.08 * rng.standard_normal(t.size)
    env = np.abs(hilbert(outer))

    n = 2048
    ms = t[:n] * 1000
    fig, axs = plt.subplots(3, 1, figsize=(4.8, 4.3), gridspec_kw=dict(hspace=0.75))
    for ax, sig, col, name in [(axs[0], normal, ACC2, "Normal"),
                               (axs[1], outer, ORG, it("Outer race"))]:
        seg = sig[:n]
        ax.plot(ms, seg, color=col, lw=0.5)
        rms, kur = np.sqrt(np.mean(seg ** 2)), kurtosis(seg, fisher=False)
        extra = "; garis merah = " + it("envelope") + " Hilbert" if col == ORG else ""
        ax.set_title(f"{name}: RMS {num(rms, 3)} g, kurtosis {num(kur)}" + extra, fontsize=7.4,
                     loc="left", color=INK)
        ax.set_ylim(-1.1, 1.1)
        ax.set_ylabel("g", fontsize=7)
        flat(ax)
    axs[1].plot(ms, env[:n], color=RED, lw=0.8)
    axs[1].set_xlabel("Waktu (milidetik), 2.048 titik = 42,67 milidetik", fontsize=6.8)
    axs[0].set_xticklabels([])

    e = env - env.mean()
    spec = np.abs(np.fft.rfft(e * np.hanning(e.size))) / e.size
    f = np.fft.rfftfreq(e.size, 1 / fs)
    m = f <= 450
    ax = axs[2]
    ax.plot(f[m], spec[m] / spec[m].max(), color=ACC, lw=0.8)
    for h in (1, 2, 3, 4):
        ax.axvline(h * bpfo, color=RED, lw=0.6, ls="--", zorder=0)
        ax.text(h * bpfo + 4, 0.88, "BPFO" if h == 1 else f"{h}×", color=RED, fontsize=6.6)
    ax.set_title(it("Envelope spectrum") + ": puncak pada BPFO 105,9 Hz dan kelipatannya",
                 fontsize=7.4, loc="left", color=INK)
    ax.set_xlabel("Frekuensi (Hz)", fontsize=6.8)
    ax.set_ylabel("Amplitudo relatif", fontsize=6.6)
    ax.set_ylim(0, 1.05)
    flat(ax)
    save(fig, "k_signal_envelope.png")


def fig_window():
    n = 120
    k = np.arange(n)
    hi = 0.15 + 0.02 * rng.standard_normal(n) + 0.85 * np.clip((k - 70) / 50, 0, None) ** 2.2
    rul = 1 - k / (n - 1)
    fig, (a, b) = plt.subplots(2, 1, figsize=(4.8, 2.9), sharex=True,
                               gridspec_kw=dict(hspace=0.25, height_ratios=[1.25, 1]))
    a.plot(k, hi, color=ACC, lw=1.0)
    w = 32
    for s, col in [(10, ACC2), (50, GRN), (86, ORG)]:
        a.add_patch(Rectangle((s, -0.05), w, 1.2, color=col, alpha=0.16, lw=0))
        a.add_patch(Rectangle((s, -0.05), w, 1.2, fill=False, ec=col, lw=0.8))
        e = s + w - 1
        b.plot([e], [rul[e]], "o", color=col, ms=5, zorder=3)
        b.annotate("", (e, rul[e]), (e, 1.18), xycoords="data",
                   arrowprops=dict(arrowstyle="->", color=col, lw=0.8), annotation_clip=False)
    a.text(11, 1.0, it("Window") + " 32 rekaman", fontsize=6.8, color=ACC2)
    a.set_ylabel("Satu " + it("feature") + " HI", fontsize=6.8)
    a.set_ylim(-0.05, 1.15)
    b.plot(k, rul, color=INK, lw=1.0)
    b.set_ylabel("Target RUL", fontsize=6.8)
    b.set_xlabel("Nomor akuisisi sampai " + it("end") + "-" + it("of") + "-" + it("life"), fontsize=6.8)
    b.set_ylim(0, 1.05)
    for ax in (a, b):
        flat(ax)
    save(fig, "k_sliding_window.png")


def fig_split():
    col = {"L": ACC, "V": ORG, "U": GRN}
    fig, axs = plt.subplots(3, 1, figsize=(4.8, 2.9), gridspec_kw=dict(hspace=0.9))

    ax = axs[0]
    for r in range(4):
        for i in range(30):
            c = "L" if i < 16 else ("V" if i < 20 else "U")
            ax.add_patch(Rectangle((i, r), 0.9, 0.8, color=col[c], lw=0))
    ax.set_title("Temporal (CWRU): tiap rekaman dipotong menurut waktu, 54/13/33%",
                 fontsize=7.2, loc="left")
    ax.annotate("", (30.5, -0.6), (0, -0.6), arrowprops=dict(arrowstyle="->", color=GRY, lw=0.6),
                annotation_clip=False)
    ax.text(30.7, -0.75, "waktu", fontsize=6.4, color=GRY, va="center")

    ax = axs[1]
    for r in range(4):
        lab = rng.permutation(["L"] * 16 + ["V"] * 4 + ["U"] * 10)
        for i, c in enumerate(lab):
            ax.add_patch(Rectangle((i, r), 0.9, 0.8, color=col[c], lw=0))
    ax.set_title("Acak berstrata (model berbasis " + it("feature") + "): potongan diacak, proporsi kelas dijaga",
                 fontsize=7.2, loc="left")

    ax = axs[2]
    lab = ["L"] * 7 + ["V"] * 2 + ["U"] * 8
    for i, c in enumerate(lab):
        ax.add_patch(Rectangle((i * 1.76, 0), 1.5, 3.8, color=col[c], lw=0))
    ax.set_title(it("Bearing") + "-" + it("wise") + " (PHM2012): satu " + it("bearing") +
                 " utuh masuk satu kelompok, 7/2/8", fontsize=7.2, loc="left")
    for ax in axs:
        ax.set_xlim(-0.2, 30)
        ax.set_ylim(-0.2, 4)
        ax.set_axis_off()
    legend_below(fig, [Patch(color=ACC, label="Data latih"), Patch(color=ORG, label="Validasi"),
                       Patch(color=GRN, label="Data uji")], ncol=3)
    fig.subplots_adjust(bottom=0.12)
    save(fig, "k_data_split.png")


# ------------------------------------------------------------ network parts

def fig_conv_block():
    n = 256
    x = 0.07 * rng.standard_normal(n)
    for c in (40, 140, 240):
        tt = np.arange(n - c)
        x[c:] += 1.0 * np.exp(-tt / 6) * np.sin(2 * np.pi * tt / 7)
    kern = np.exp(-np.arange(16) / 6) * np.sin(2 * np.pi * np.arange(16) / 7)
    conv = np.convolve(x, kern[::-1], mode="same")
    bn = (conv - conv.mean()) / conv.std()
    relu = np.maximum(bn, 0)
    pool = relu.reshape(-1, 2).max(1)
    steps = [(x, INK, "Potongan " + it("raw signal") + " (masukan)"),
             (conv, ACC, "Setelah Conv1D: " + it("kernel") + " menyorot bentuk impuls"),
             (bn, ACC2, "Setelah BatchNorm: skala diseragamkan, rata-rata 0 dan simpangan baku 1"),
             (relu, GRN, "Setelah ReLU: nilai negatif dijadikan nol"),
             (pool, ORG, "Setelah MaxPool 2: panjang menjadi separuh, puncak dipertahankan")]
    fig, axs = plt.subplots(5, 1, figsize=(4.8, 4.4), gridspec_kw=dict(hspace=0.95))
    for ax, (s, c, title) in zip(axs, steps):
        ax.plot(np.arange(s.size), s, color=c, lw=0.8)
        ax.set_xlim(0, n if s.size == n else n // 2)
        ax.set_title(title, fontsize=7.2, loc="left", color=INK)
        flat(ax)
        ax.set_yticks([])
        ax.set_xticks([0, s.size // 2, s.size])
    axs[-1].set_xlabel("Posisi titik", fontsize=6.8)
    save(fig, "k_conv_block.png")


def fig_dropout_softmax():
    fig = plt.figure(figsize=(4.9, 2.5))
    ax = fig.add_axes([0.0, 0.08, 0.44, 0.86])
    layers = [4, 6, 6, 3]
    pos = [[(i * 1.0, (j - (n - 1) / 2) * 0.62) for j in range(n)] for i, n in enumerate(layers)]
    drop = {(1, 1), (1, 4), (2, 0), (2, 3), (2, 5)}
    for i in range(len(layers) - 1):
        for a_, pa in enumerate(pos[i]):
            for b_, pb in enumerate(pos[i + 1]):
                off = (i, a_) in drop or (i + 1, b_) in drop
                ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color="#e2e6ec" if off else ACC2,
                        lw=0.35 if off else 0.6, zorder=1)
    for i, layer in enumerate(pos):
        for j, (px, py) in enumerate(layer):
            off = (i, j) in drop
            ax.add_patch(Circle((px, py), 0.13, fc="white" if off else ACC, ec=GRY if off else ACC,
                                lw=0.8, zorder=2))
            if off:
                ax.plot([px - 0.09, px + 0.09], [py - 0.09, py + 0.09], color=RED, lw=0.9, zorder=3)
                ax.plot([px - 0.09, px + 0.09], [py + 0.09, py - 0.09], color=RED, lw=0.9, zorder=3)
    ax.set_xlim(-0.3, 3.3)
    ax.set_ylim(-2.0, 2.0)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title(it("Dropout") + ": neuron bertanda silang dimatikan acak", fontsize=7.2)

    cls = ["Normal", "IR07", "IR14", "IR21", "OR07", "OR14", "OR21", "B07", "B14", "B21"]
    z = np.array([0.4, 1.2, 3.1, 0.9, -0.3, 0.2, 0.1, 0.6, 1.9, 0.3])
    p = np.exp(z) / np.exp(z).sum()
    x = np.arange(10)
    top = fig.add_axes([0.55, 0.62, 0.43, 0.26])
    top.bar(x, z, 0.6, color="#b8c4d3")
    top.axhline(0, color="#9aa3b2", lw=0.5)
    top.set_title("Skor mentah (" + it("logit") + "), boleh negatif", fontsize=7, loc="left")
    bot = fig.add_axes([0.55, 0.2, 0.43, 0.26])
    bot.bar(x, p * 100, 0.6, color=[RED if v == p.max() else ACC for v in p])
    bot.text(2, p.max() * 100 + 3, num(p.max() * 100, 0) + "%", fontsize=6.6, color=RED, ha="center")
    bot.set_title("Setelah Softmax: peluang, jumlahnya 100%", fontsize=7, loc="left")
    bot.set_ylim(0, 70)
    for ax_ in (top, bot):
        ax_.set_xticks(x)
        ax_.set_yticks([])
        for sp in ("top", "right", "left"):
            ax_.spines[sp].set_visible(False)
        ax_.spines["bottom"].set_color("#9aa3b2")
        ax_.tick_params(length=0)
    top.set_xticklabels([])
    bot.set_xticklabels(cls, rotation=60, fontsize=5.8)
    save(fig, "k_dropout_softmax.png")


# ------------------------------------------------------------ training

def _loss(x, y):
    return 0.5 * x ** 2 + 2.0 * y ** 2


def _gd(lr, start=(-2.6, 1.2), steps=12):
    p = np.array(start, float)
    out = [p.copy()]
    for _ in range(steps):
        p = p - lr * np.array([p[0], 4.0 * p[1]])
        out.append(p.copy())
    return np.array(out)


def fig_lr_surface():
    g1, g2 = np.linspace(-3, 3, 40), np.linspace(-2.1, 2.1, 34)
    X, Y = np.meshgrid(g1, g2)
    Z = _loss(X, Y)
    runs = [(0.02, GRY, "Terlalu kecil (0,02)", "belum sampai"),
            (0.2, GRN, "Pas (0,2)", "sampai di dasar"),
            (0.49, RED, "Terlalu besar (0,49)", "memantul dari\nlereng ke lereng")]
    fig = plt.figure(figsize=(5.4, 2.3))
    for i, (lr, col, title, note) in enumerate(runs):
        ax = fig.add_axes([i / 3, 0.0, 1 / 3, 0.9], projection="3d", computed_zorder=False)
        ax.plot_surface(X, Y, Z, cmap=CMAP, alpha=0.45, lw=0, zorder=1)
        path = _gd(lr)
        ax.plot(*path.T, _loss(*path.T) + 0.1, color=col, lw=1.2, marker="o", ms=2.2, zorder=4)
        ax.scatter([0], [0], [0], color=INK, s=12, marker="*", zorder=5)
        ax.set_zlim(0, 9)
        style(ax, elev=38, azim=-62, ticks=False, zoom=0.95)
        ax.set_xlabel(it("Weight") + " 1", fontsize=6.4, labelpad=-12)
        ax.set_ylabel(it("Weight") + " 2", fontsize=6.4, labelpad=-12)
        ax.set_zlabel(it("Loss") if i == 0 else "", fontsize=6.4, labelpad=-12)
        ax.set_title(title + "\n" + note, fontsize=7.2, color=col if col != GRY else INK, pad=-2)
    fig.text(0.5, 1.08, "12 langkah " + it("gradient descent") + " dari titik awal yang sama; bintang = minimum",
             ha="center", fontsize=7, color=INK)
    save(fig, "k_lr_surface.png")


def fig_adam():
    f = lambda x, y: 0.05 * x ** 2 + 2.0 * y ** 2
    grad = lambda p: np.array([0.1 * p[0], 4.0 * p[1]])
    start = np.array([-4.2, 1.0])
    p, sgd = start.copy(), [start.copy()]
    for _ in range(40):
        p = p - 0.45 * grad(p)
        sgd.append(p.copy())
    p, m, v, adam = start.copy(), np.zeros(2), np.zeros(2), [start.copy()]
    for t in range(1, 41):
        gr = grad(p)
        m = 0.9 * m + 0.1 * gr
        v = 0.999 * v + 0.001 * gr ** 2
        mh, vh = m / (1 - 0.9 ** t), v / (1 - 0.999 ** t)
        p = p - 0.15 * mh / (np.sqrt(vh) + 1e-8)
        adam.append(p.copy())
    sgd, adam = np.array(sgd), np.array(adam)
    X, Y = np.meshgrid(np.linspace(-4.6, 1.2, 200), np.linspace(-1.4, 1.4, 120))
    fig, ax = plt.subplots(figsize=(4.8, 2.6))
    ax.contourf(X, Y, f(X, Y), levels=14, cmap=CMAP, alpha=0.55)
    ax.contour(X, Y, f(X, Y), levels=14, colors="white", linewidths=0.4)
    ax.plot(*sgd.T, color=ORG, lw=1.0, marker="o", ms=2.4, label=it("Gradient descent") + " biasa: zig-zag")
    ax.plot(*adam.T, color=ACC, lw=1.2, marker="o", ms=2.4, label="Adam: langkah tiap " + it("weight") + " disesuaikan")
    ax.plot([0], [0], "*", color=INK, ms=7)
    ax.text(0.1, 0.12, "minimum", fontsize=6.6)
    ax.plot(*start, "s", color=INK, ms=3.5)
    ax.text(start[0] + 0.08, start[1] + 0.1, "awal", fontsize=6.6)
    ax.set_xlabel(it("Weight") + " 1 (lereng landai)", fontsize=6.8)
    ax.set_ylabel(it("Weight") + " 2 (lereng curam)", fontsize=6.8)
    ax.legend(fontsize=6.4, frameon=False, loc="lower right")
    ax.set_title("Posisi setelah 40 langkah dari titik awal yang sama", fontsize=7.2, loc="left")
    flat(ax, grid=False)
    save(fig, "k_adam_vs_gd.png")


def fig_training():
    e = np.arange(1, 81)
    tr = 0.08 + 1.2 * np.exp(-e / 9) + 0.01 * rng.standard_normal(80)
    va = 0.2 + 1.1 * np.exp(-e / 8) + 0.0026 * np.clip(e - 26, 0, None) ** 1.25 + 0.015 * rng.standard_normal(80)
    best = int(np.argmin(va[:45])) + 1
    stop = best + 15
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.0, 2.4), gridspec_kw=dict(wspace=0.32))
    a.plot(e[:stop], tr[:stop], color=ACC, lw=1.0, label=it("Loss") + " data latih")
    a.plot(e[:stop], va[:stop], color=ORG, lw=1.0, label=it("Loss") + " validasi")
    a.plot(e[stop:], tr[stop:], color=ACC, lw=0.8, ls=":", alpha=0.6)
    a.plot(e[stop:], va[stop:], color=ORG, lw=0.8, ls=":", alpha=0.6)
    a.axvspan(best, stop, color="#fdf3e3", zorder=0)
    a.plot([best], [va[best - 1]], "o", color=GRN, ms=4.5)
    a.annotate("model terbaik\ndisimpan", (best, va[best - 1]), (best - 22, va[best - 1] + 0.5),
               fontsize=6.4, arrowprops=dict(arrowstyle="-", color=GRY, lw=0.5))
    a.text(best + 0.8, 0.62, it("patience") + "\n15 " + it("epoch"), fontsize=6.4, color=ORG)
    a.axvline(stop, color=RED, lw=0.8)
    a.text(stop + 1.5, 0.9, "berhenti\n(" + it("early") + "\n" + it("stopping") + ")", fontsize=6.4, color=RED)
    a.text(52, 0.42, it("overfitting"), fontsize=6.4, color=GRY, rotation=12)
    a.set_xlabel(it("Epoch"), fontsize=6.8)
    a.set_ylim(0, 1.45)
    a.legend(fontsize=6.2, frameon=False, loc="upper right")
    a.set_title("(a) " + it("Early stopping"), fontsize=7.4, loc="left")
    flat(a)

    ep = np.arange(0, 75.01, 0.25)
    lr = np.where(ep < 5, 8 * ep / 5, 4 * (1 + np.cos(np.pi * (ep - 5) / 70)))
    b.plot(ep, lr, color=ACC, lw=1.2)
    b.axvspan(0, 5, color="#e8f0f8", zorder=0)
    b.text(6, 8.2, it("warmup") + " 5 " + it("epoch"), fontsize=6.4, color=ACC)
    b.text(30, 5.6, it("cosine annealing"), fontsize=6.6, color=ACC)
    b.set_xlabel(it("Epoch"), fontsize=6.8)
    b.set_ylabel(it("Learning rate") + r" ($\times\ 10^{-4}$)", fontsize=6.6)
    b.set_ylim(0, 9.2)
    b.set_title("(b) Jadwal " + it("learning rate") + " AdamW", fontsize=7.4, loc="left")
    flat(b)
    save(fig, "k_training_curves.png")


# ------------------------------------------------------------ metrics

def _rmse_r2(y, p):
    rmse = np.sqrt(np.mean((y - p) ** 2))
    r2 = 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)
    return rmse, r2


def fig_metrics():
    k = np.linspace(0, 1, 160)
    y = 1 - k
    good = y + 0.06 * rng.standard_normal(k.size)
    late = np.where(k < 0.85, 0.5 + 0.05 * rng.standard_normal(k.size),
                    0.5 - (k - 0.85) / 0.15 * 0.45 + 0.05 * rng.standard_normal(k.size))
    fig, axs = plt.subplots(1, 2, figsize=(5.0, 2.3), sharey=True, gridspec_kw=dict(wspace=0.12))
    for ax, p, title in [(axs[0], good, "(a) Mengikuti tren sejak awal"),
                         (axs[1], late, "(b) Datar di fase sehat, turun di akhir")]:
        rmse, r2 = _rmse_r2(y, p)
        ax.fill_between(k, y, p, color=ORG, alpha=0.18, lw=0)
        ax.plot(k, y, color=INK, lw=1.1, label="RUL sebenarnya")
        ax.plot(k, p, color=ACC, lw=0.7, label="Estimasi model")
        ax.text(0.03, 0.06, f"RMSE {num(rmse, 3)}\nR² {num(r2)}", fontsize=6.8, color=INK,
                transform=ax.transAxes)
        ax.set_title(title, fontsize=7.2, loc="left")
        ax.set_xlabel("Fraksi umur yang sudah berjalan", fontsize=6.6)
        ax.set_ylim(-0.1, 1.15)
        flat(ax)
    axs[0].set_ylabel("Fraksi RUL", fontsize=6.8)
    axs[0].legend(fontsize=6.2, frameon=False, loc="upper right")
    save(fig, "k_rmse_r2.png")


def fig_stats():
    n = 300
    x = rng.standard_normal(n)
    y = 0.3 * x + np.sqrt(1 - 0.09) * rng.standard_normal(n)
    r_obs = np.corrcoef(x, y)[0, 1]
    B = 1000
    null = np.array([np.corrcoef(x, rng.permutation(y))[0, 1] for _ in range(B)])
    p = (np.sum(np.abs(null) >= abs(r_obs)) + 1) / (B + 1)
    boot = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        boot.append(np.corrcoef(x[i], y[i])[0, 1])
    boot = np.array(boot)
    lo, hi = np.percentile(boot, [2.5, 97.5])

    fig, (a, b) = plt.subplots(1, 2, figsize=(5.0, 2.4), gridspec_kw=dict(wspace=0.28))
    a.hist(null, bins=40, color="#c9d3df", edgecolor="white", lw=0.3)
    a.axvline(r_obs, color=RED, lw=1.2)
    a.text(r_obs - 0.02, a.get_ylim()[1] * 0.82, f"r data asli\n{num(r_obs)}", color=RED,
           fontsize=6.6, ha="right")
    a.text(-0.2, a.get_ylim()[1] * 0.98, "p < 0,001", fontsize=6.6, color=INK, va="top")
    a.set_title("(a) " + it("Permutation test") + ", B = 1.000", fontsize=7.2, loc="left")
    a.set_xlabel("r setelah pasangan data diacak", fontsize=6.6)
    a.set_yticks([])
    flat(a, grid=False)

    b.hist(boot, bins=40, color="#c9d9ea", edgecolor="white", lw=0.3)
    b.axvspan(lo, hi, color=GRN, alpha=0.15, lw=0)
    b.axvline(r_obs, color=RED, lw=1.0)
    b.text(0.02, 0.97, f"CI 95%:\n{num(lo)} sampai {num(hi)}", fontsize=6.6, color=GRN,
           va="top", ha="left", transform=b.transAxes)
    b.set_title("(b) " + it("Bootstrap") + ", B = 1.000", fontsize=7.2, loc="left")
    b.set_xlabel("r dari sampel ulang", fontsize=6.6)
    b.set_yticks([])
    flat(b, grid=False)
    save(fig, "k_permutation_bootstrap.png")
    return r_obs, p, lo, hi


if __name__ == "__main__":
    fig_pf()
    compose(["bab1/ball_bearing_components.png", "bab1/ball_bearing_machining.png"], "k_ctx_bearing.png")
    compose(["bab3/phm2012_test_rig.png", "bab3/xjtu_sy_test_rig.png"], "k_ctx_rigs.png")
    fig_signal()
    fig_window()
    fig_split()
    fig_conv_block()
    fig_dropout_softmax()
    fig_lr_surface()
    fig_adam()
    fig_training()
    fig_metrics()
    print("stats:", fig_stats())
