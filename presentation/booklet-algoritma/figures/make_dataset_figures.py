"""Dataset figures for Bab 2 of cerita-algoritma.md.

These figures are drawn from the recordings themselves, not from synthetic
data: CWRU (.mat, drive-end 48 kHz, 1 HP), PHM2012 Bearing1_1, XJTU-SY
Bearing1_1 and the SKF Observer trend export of OR-1. The datasets live in
research/data-bearing, which is local only, so this script runs only on a
machine that has them. The acquisition counts in the split figure are the file
counts of each bearing folder and match Gambar III.6 of the manuscript.

Run from anywhere:  python3 make_dataset_figures.py
"""
import glob
import io

import numpy as np
import pandas as pd
import scipy.io as sio
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy.stats import kurtosis

from make_figures import ACC, ACC2, GRN, GRY, INK, ORG, RED, REPO, Patch, comma, it, plt, save
from make_story_figures import LINE, SOFT, bare, flat, num

DATA = REPO / "research/data-bearing"
SETCOL = {"latih": ACC, "validasi": ORG, "uji": GRN}


# ------------------------------------------------------------- 1 CWRU classes

def cwru(name):
    m = sio.loadmat(DATA / "cwru" / f"{name}.mat")
    return m[next(k for k in m if k.endswith("DE_time"))].ravel()


def fig_cwru_classes():
    grid = [("Inner race", ACC, ["IR007_1_110", "IR014_1_175", "IR021_1_214"]),
            ("Outer race", ORG, ["OR007_6_1_136", "OR014_6_1_202", "OR021_6_1_239"]),
            ("Ball", GRN, ["B007_1_123", "B014_1_190", "B021_1_227"])]
    fig = plt.figure(figsize=(5.9, 3.9))
    gs = GridSpec(4, 3, figure=fig, hspace=0.5, wspace=0.08, left=0.12, right=0.99, top=0.93, bottom=0.07)
    start = 48000                      # one second into every recording

    def panel(ax, x, color, ylim):
        seg = x[start:start + 2048]
        ax.plot(np.arange(2048) / 48, seg, color=color, lw=0.35)
        ax.set_ylim(-ylim, ylim); ax.set_xlim(0, 2048 / 48)
        ax.text(1.0, 1.03, "RMS " + num(np.sqrt(np.mean(x ** 2)), 2) + " g, kurtosis " +
                num(kurtosis(seg, fisher=False), 1), transform=ax.transAxes, fontsize=5.8,
                ha="right", va="bottom", color=INK)
        flat(ax, grid=False); ax.set_yticks([-ylim, 0, ylim]); ax.tick_params(labelsize=5.6)

    ax = fig.add_subplot(gs[0, 0])
    panel(ax, cwru("Time_Normal_1_098"), GRY, 0.4)
    ax.set_ylabel("Normal", fontsize=6.8, rotation=0, ha="right", va="center", labelpad=6)
    ax.set_xticklabels([])
    note = fig.add_subplot(gs[0, 1:]); note.axis("off")
    note.text(0.04, 0.5, "Satu panel adalah satu segmen 2.048 titik, atau 42,67 milidetik pada 48 kHz.\n"
              "Sumbu tegak dalam g; skalanya berbeda di setiap baris.\n"
              "RMS dihitung dari seluruh rekaman, kurtosis dari segmen yang digambar.",
              fontsize=6.4, color=INK, va="center", linespacing=1.5)
    for r, (label, color, files) in enumerate(grid, start=1):
        sigs = [cwru(f) for f in files]
        ylim = float(np.ceil(max(np.abs(s[start:start + 2048]).max() for s in sigs) * 10) / 10)
        for c, (sig, size) in enumerate(zip(sigs, ["0,007 inci", "0,014 inci", "0,021 inci"])):
            ax = fig.add_subplot(gs[r, c])
            panel(ax, sig, color, ylim)
            if c:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(it(label), fontsize=6.8, rotation=0, ha="right", va="center", labelpad=6)
            if r == 1:
                ax.text(0.0, 1.03, size, transform=ax.transAxes, fontsize=6.6, color=INK,
                        va="bottom", weight="bold")
            if r < 3:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("milidetik", fontsize=6.2, labelpad=1)
    save(fig, "d_cwru_classes.png")


# ------------------------------------------------------------- 2 run-to-failure

def phm_bearing(name="1_1"):
    df = pd.read_parquet(glob.glob(str(DATA / f"processed/phm2012/{name}_*.parquet"))[0])
    h = df["h"].to_numpy().reshape(-1, 2560)
    return h


def xjtu_bearing(folder="35Hz12kN/Bearing1_1"):
    files = sorted(glob.glob(str(DATA / "xtju-sy" / folder / "*.csv")),
                   key=lambda p: int(p.rsplit("/", 1)[1][:-4]))
    return np.stack([pd.read_csv(f).iloc[:, 0].to_numpy() for f in files])


def fig_rtf_life():
    sets = [("PHM2012, " + it("bearing") + " 1_1", phm_bearing(), 0.1, "2.560 titik, 0,1 detik, setiap 10 detik"),
            ("XJTU-SY, " + it("bearing") + " 1_1", xjtu_bearing(), 1.28, "32.768 titik, 1,28 detik, setiap 1 menit")]
    fig = plt.figure(figsize=(5.9, 3.5))
    gs = GridSpec(2, 2, figure=fig, hspace=0.62, wspace=0.3, left=0.08, right=0.93, top=0.92, bottom=0.11)
    for c, (title, x, dur, cadence) in enumerate(sets):
        n = x.shape[0]
        rms = np.sqrt((x ** 2).mean(axis=1))
        ax = fig.add_subplot(gs[0, c])
        ax.plot(np.arange(1, n + 1), rms, color=ACC, lw=0.8)
        ax.set_ylabel("RMS (g)", fontsize=6.6, color=ACC); flat(ax)
        ax.set_xlabel("Nomor rekaman", fontsize=6.6, labelpad=1)
        ax.set_title(title + ": " + f"{n:,}".replace(",", ".") + " rekaman", fontsize=7.2, loc="left", color=INK)
        ax2 = ax.twinx()
        ax2.plot([1, n], [1, 0], color=RED, lw=0.9, ls="--")
        ax2.set_ylim(-0.05, 1.05); ax2.set_yticks([0, 0.5, 1]); ax2.yaxis.set_major_formatter(comma)
        ax2.tick_params(labelsize=6.2, length=2, color=LINE)
        for sp in ("top", "left", "bottom"):
            ax2.spines[sp].set_visible(False)
        ax2.spines["right"].set_color(LINE); ax2.spines["right"].set_linewidth(0.6)
        if c == 1:
            ax2.set_ylabel("Label fraksi RUL", fontsize=6.6, color=RED)
        picks = [0, n // 2, n - 1]
        for i in picks:
            ax.axvline(i + 1, color=ORG, lw=0.6, ls=":")

        ax = fig.add_subplot(gs[1, c])
        lim = np.abs(x[picks]).max() * 1.05
        step = max(1, x.shape[1] // 2560)
        for j, i in enumerate(picks):
            seg = x[i][::step]
            ax.plot(j * 1.15 + np.linspace(0, 1, seg.size), seg, color=ORG if j else GRY, lw=0.3)
            ax.text(j * 1.15 + 0.5, -lim * 1.28, ["awal", "tengah", "akhir"][j] + ", ke-" +
                    f"{i + 1:,}".replace(",", "."), fontsize=6.0, ha="center", color=INK)
        ax.set_ylim(-lim, lim); ax.set_xticks([]); flat(ax, grid=False)
        ax.set_ylabel("g", fontsize=6.6)
        ax.set_title("Tiga rekaman: " + cadence, fontsize=6.6, loc="left", color=INK)
    save(fig, "d_rtf_life.png")


# ------------------------------------------------------------- 3 splits

PHM = {"1_1": (2803, "latih"), "1_2": (871, "latih"), "1_3": (2375, "uji"), "1_4": (1428, "latih"),
       "1_5": (2463, "validasi"), "1_6": (2448, "uji"), "1_7": (2259, "uji"),
       "2_1": (911, "latih"), "2_2": (797, "validasi"), "2_3": (1955, "latih"), "2_4": (751, "uji"),
       "2_5": (2311, "latih"), "2_6": (701, "uji"), "2_7": (230, "uji"),
       "3_1": (515, "latih"), "3_2": (1637, "uji"), "3_3": (434, "uji")}
XJTU = {"1_1": (123, "latih"), "1_2": (161, "latih"), "1_3": (158, "latih"), "1_4": (122, "validasi"),
        "1_5": (52, "uji"),
        "2_1": (491, "latih"), "2_2": (161, "latih"), "2_3": (533, "uji"), "2_4": (42, "latih"),
        "2_5": (339, "validasi"),
        "3_1": (2538, "latih"), "3_2": (2496, "latih"), "3_3": (371, "uji"), "3_4": (1515, "latih"),
        "3_5": (114, "validasi")}


def fig_split():
    fig = plt.figure(figsize=(5.9, 4.3))
    gs = GridSpec(3, 1, figure=fig, height_ratios=[0.62, 1, 1], hspace=0.62,
                  left=0.1, right=0.985, top=0.95, bottom=0.08)

    ax = fig.add_subplot(gs[0]); ax.axis("off"); ax.set_xlim(0, 2300); ax.set_ylim(-0.25, 2.5)
    rows = [(1.45, [("latih", 1240), ("validasi", 310), ("uji", 750)],
             "Temporal (WDCNN): tiap rekaman dipotong menurut waktu"),
            (0.2, [("latih", 1550), ("uji", 750)],
             "Acak berstrata (SVM, LR, " + it("tree") + "): segmen diacak, proporsi kelas dijaga")]
    for y, parts, label in rows:
        x0 = 0
        for name, k in parts:
            ax.barh(y, k, left=x0, height=0.5, color=SETCOL[name], edgecolor="white", lw=0.8)
            ax.text(x0 + k / 2, y, f"{k:,}".replace(",", "."), ha="center", va="center", fontsize=6.6, color="white")
            x0 += k
        ax.text(0, y + 0.36, label, fontsize=6.6, color=INK, va="bottom")
    ax.set_title("CWRU: 2.300 segmen, 230 per kelas", fontsize=7.4, loc="left", color=INK, pad=8)

    for k, (name, data, unit) in enumerate([("PHM2012: 17 " + it("bearing") + ", pembagian 7 / 2 / 8", PHM, 2560),
                                            ("XJTU-SY: 15 " + it("bearing") + ", pembagian 9 / 3 / 3", XJTU, 32768)]):
        ax = fig.add_subplot(gs[k + 1])
        xs, x = [], 0.0
        prev = None
        for b in data:
            if prev and b[0] != prev:
                x += 0.7
            xs.append(x); x += 1; prev = b[0]
        vals = [v for v, _ in data.values()]
        ax.bar(xs, vals, color=[SETCOL[s] for _, s in data.values()], width=0.78)
        for xi, v in zip(xs, vals):
            ax.text(xi, v + max(vals) * 0.02, f"{v:,}".replace(",", "."), ha="center", fontsize=5.4, color=INK)
        flat(ax, fmt="y"); ax.grid(axis="x", visible=False)
        ax.set_xticks(xs); ax.set_xticklabels(list(data), fontsize=6.0)
        ax.set_ylim(0, max(vals) * 1.16); ax.set_ylabel("Jumlah rekaman", fontsize=6.6)
        ax.set_title(name, fontsize=7.4, loc="left", color=INK)
        for cond in "123":
            idx = [xi for xi, b in zip(xs, data) if b[0] == cond]
            ax.text(np.mean(idx), -max(vals) * 0.3, f"kondisi operasi {cond}", ha="center", fontsize=6.0, color=GRY)
    fig.legend(handles=[Patch(color=SETCOL[s], label="data " + s) for s in SETCOL], fontsize=6.4, frameon=False,
               loc="upper right", ncol=3, bbox_to_anchor=(0.985, 0.995), handlelength=1.2, columnspacing=1.0)
    save(fig, "d_split.png")


# ------------------------------------------------------------- 4 SKF trend

def fig_skf_trend():
    def trend(fname):
        raw = open(DATA / "skf-ch15-or1-6m" / fname, encoding="utf-8-sig").read()
        t = pd.read_html(io.StringIO(raw))[0].iloc[1:, :2]
        d = pd.to_datetime(t.iloc[:, 0], format="%d/%m/%y %I:%M:%S %p", errors="coerce")
        v = pd.to_numeric(t.iloc[:, 1], errors="coerce")
        ok = d.notna() & v.notna() & (d >= "2023-04-01") & (d < "2023-09-01")
        return d[ok].to_numpy(), v[ok].to_numpy()

    rows = [("A (" + it("acceleration") + ")", "Ch1-01-R-A-NDE.xls", ACC),
            ("V (" + it("velocity") + ")", "CH1-01-R-V-NDE.xls", GRN),
            ("ENV (" + it("envelope") + ")", "Ch1-01-R-ENV-NDE.xls", ORG)]
    fig, axs = plt.subplots(3, 1, figsize=(5.6, 2.9), sharex=True, gridspec_kw=dict(hspace=0.3))
    fig.subplots_adjust(left=0.1, right=0.98, top=0.96, bottom=0.1)
    for ax, (label, fname, color) in zip(axs, rows):
        d, v = trend(fname)
        ax.plot(d, v, color=color, lw=0.5, marker="o", ms=1.3)
        flat(ax, fmt="y")
        ax.text(0.01, 0.92, label, transform=ax.transAxes, fontsize=6.6, va="top", color=INK)
    import matplotlib.dates as mdates
    axs[-1].xaxis.set_major_locator(mdates.MonthLocator())
    bulan = {4: "April", 5: "Mei", 6: "Juni", 7: "Juli", 8: "Agustus", 9: "September"}
    axs[-1].xaxis.set_major_formatter(lambda x, _: bulan.get(mdates.num2date(x).month, ""))
    save(fig, "d_skf_trend.png")


# ------------------------------------------------------------- 5 pipeline

def fig_pipeline():
    lanes = ["Model klasik", "WDCNN", it("Backbone") + " RUL"]
    stages = ["Data", "Pengolahan", "Model", "Penjelas", "Pemeriksaan"]
    cells = [
        ["CWRU\nsegmen 2.048 titik",
         "CWRU\nsegmen 2.048 titik",
         "PHM2012 dan XJTU-SY\nrekaman dua " + it("channel")],
        ["sembilan " + it("feature") + " statistik\nper segmen",
         "Z-score dengan statistik\ndata latih",
         "HI 36-D, Min–Max,\n" + it("window") + " 64 atau 32 rekaman"],
        ["SVM-RBF, LR,\nDT, RF, XGBoost",
         "WDCNN\n60.710 parameter",
         "tiga " + it("backbone") + "\n" + it("hidden state") + " d = 128"],
        ["SHAP KernelExplainer\ndan TreeExplainer",
         "SHAP DeepExplainer\n300 " + it("background") + ", 500 segmen uji\nlalu FSM per kelas",
         "Top-k SAE\n1.024 " + it("feature") + ", k = 51"],
        ["sumbangan setiap " + it("feature") + "\nper kelas",
         "stabilitas, " + it("discriminability") + ",\nmonotonisitas, garis BPFx",
         "korelasi dengan amplitudo BPFx,\n|r| ≥ 0,30, " + it("bootstrap") + ", " + it("permutation") + ",\ndua kontrol negatif"],
    ]
    fill = [SOFT, SOFT, "#dfe9f4", "#fdf3e3", "#e6f1e9"]
    edge = [ACC2, ACC2, ACC, ORG, GRN]
    fig, ax = plt.subplots(figsize=(5.9, 4.1))
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    ax.set_xlim(0, 12.2); ax.set_ylim(0, 8.3); ax.axis("off")
    W, H, X0, DX, DY = 3.35, 1.08, 1.75, 3.5, 1.5
    for c, lane in enumerate(lanes):
        ax.text(X0 + c * DX + W / 2, 7.95, lane, ha="center", va="center", fontsize=7.6, weight="bold", color=INK)
    for r, stage in enumerate(stages):
        y = 6.45 - r * DY
        ax.text(1.55, y + H / 2, stage, ha="right", va="center", fontsize=7.0, color=edge[r], weight="bold")
        for c in range(3):
            x = X0 + c * DX
            ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0,rounding_size=0.1",
                                        fc=fill[r], ec=edge[r], lw=0.8))
            ax.text(x + W / 2, y + H / 2, cells[r][c], ha="center", va="center", fontsize=6.3,
                    color=INK, linespacing=1.25)
            if r < len(stages) - 1:
                ax.add_patch(FancyArrowPatch((x + W / 2, y - 0.03), (x + W / 2, y - DY + H + 0.03),
                                             arrowstyle="-|>", mutation_scale=7, color=GRY, lw=0.9))
    save(fig, "d_pipeline.png")


if __name__ == "__main__":
    fig_cwru_classes()
    fig_rtf_life()
    fig_split()
    fig_skf_trend()
    fig_pipeline()
