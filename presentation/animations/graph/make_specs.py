#!/usr/bin/env python3
"""Write specs/*.json for build.py from the inference-engine replay runs.

Every point is the mean of a block of consecutive recordings, so the line keeps
the real shape of the run; nothing is interpolated or invented.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "research" / "inference-engine" / "runs"
SPECS = Path(__file__).resolve().parent / "specs"


def blocks(ts, xs, n):
    """Mean of the recordings in each of n equal time bins (a bin with no
    recording repeats the previous value)."""
    t0, t1 = ts[0], ts[-1]
    out, last = [], xs[0]
    for i in range(n):
        a, b = t0 + (t1 - t0) * i / n, t0 + (t1 - t0) * (i + 1) / n
        v = [x for t, x in zip(ts, xs) if a <= t < b or (i == n - 1 and t == t1)]
        last = sum(v) / len(v) if v else last
        out.append(last)
    return out


def ticks(t_values, n_pts, step, unit):
    """Label positions (point index) for every `step` units of elapsed time."""
    t0, t1 = t_values[0], t_values[-1]
    out, v = [], 0.0
    while v <= t1 + 1e-9:
        if v >= t0:
            out.append([round((v - t0) / (t1 - t0) * (n_pts - 1), 2), f"{v:g}".replace(".", ",") + unit])
        v += step
    return out


def load(name):
    return json.loads((RUNS / name).read_text())


def write(name, spec):
    SPECS.mkdir(exist_ok=True)
    (SPECS / f"{name}.json").write_text(json.dumps(spec, ensure_ascii=False, indent=1))
    print(name, len(spec["values"]), "points, first", round(spec["values"][0], 3), "last", round(spec["values"][-1], 3))


# 1. RMS of bearing 1_3 over its whole life (one recording every 10 s)
d = load("phm2012__1_3__20260628_152856.json")
fr = d["frames"]
hours = [f["elapsed_s"] / 3600 for f in fr]
N = 120
write("g1-rms-bearing-1_3", {
    "label": "RMS vibrasi horizontal, bearing 1_3 (PHM2012)",
    "values": blocks(hours, [f["hi"]["rms_h"] for f in fr], N),
    "ticks": ticks(hours, N, 1, " jam"),
    "xtitle": "waktu operasi sampai bearing gagal, " + f"{len(fr):,}".replace(",", ".") + " rekaman tiap 10 detik",
    "suffix": " g", "decimals": 1,
})

# 2. Predicted RUL of the same bearing against the ground truth
live = [f for f in fr if not f["warmup"]]
hrs = [f["elapsed_s"] / 3600 for f in live]
write("g2-rul-bearing-1_3", {
    "label": "Estimasi RUL, bearing 1_3 (PHM2012)",
    "values": blocks(hrs, [f["pred_rul"] for f in live], N),
    "ref": blocks(hrs, [f["gt_rul"] for f in live], N),
    "legend": ["estimasi Mamba-xLSTM-Net", "RUL sebenarnya (ground truth)"],
    "ticks": ticks(hrs, N, 1, " jam"),
    "xtitle": "waktu operasi (RUL dinyatakan sebagai fraksi umur: 1 = baru, 0 = gagal)",
    "ymax": 1, "decimals": 2,
})

# 3. SKF OR-1 channel 3-02 (drive end), one recording per day, no ground truth
s = load("skf_ch15_or1__ch3_02_de__20260628_161147.json")
live = [f for f in s["frames"] if not f["warmup"]]
days = [f["elapsed_s"] / 86400 for f in live]   # day 0 = 1 April 2023 (run meta)
n = 60
months = [[61, "Jun 2023"], [91, "Jul 2023"], [122, "Agu 2023"], [153, "Sep 2023"]]
write("g3-rul-skf-or1", {
    "label": "Estimasi RUL, mesin grinding OR-1 PT SKF Indonesia, channel 3-02",
    "values": blocks(days, [f["pred_rul"] for f in live], n),
    "ticks": [[round((d - days[0]) / (days[-1] - days[0]) * (n - 1), 2), m] for d, m in months if days[0] <= d <= days[-1] + 1],
    "xtitle": "Juni sampai akhir Agustus 2023 (tanpa ground truth: model PHM2012 dipakai tanpa latih ulang)",
    "ref": [0.2] * n,   # Critical zone threshold, stageFor() in inference-engine web/app.js
    "legend": ["estimasi Mamba-xLSTM-Net", "batas zona Critical, RUL 0,2"],
    "ymax": 0.5, "decimals": 2,
})

# 4. WDCNN train loss, as printed every 10 epochs by the Journal1 notebook
#    (cell 26; early stopping at epoch 69, best epoch 54)
import re
nb = json.loads((ROOT / "research" / "notebooks" / "Journal1_Fault Signature Maps.ipynb").read_text())
log = "".join("".join(o.get("text", [])) for c in nb["cells"] if c["cell_type"] == "code" for o in c.get("outputs", []))
pts = [(int(e), float(l)) for e, l in re.findall(r"Epoch (\d+): train_loss=([\d.]+)", log)]
pts = sorted(dict(pts).items())
write("g4-wdcnn-train-loss", {
    "label": "Train loss WDCNN pada CWRU",
    "values": [l for _, l in pts],
    "ticks": [[i, f"epoch {e}"] for i, (e, _) in enumerate(pts)],
    "xtitle": "nilai tiap 10 epoch; early stopping pada epoch 69, model terbaik pada epoch 54",
    "decimals": 4, "draw": 3.4,
})

# 5. Validation RMSE per epoch of the PHM2012 Mamba-xLSTM-Net run whose
#    checkpoint (epoch 71) the inference engine replays
import csv
run = ROOT / "research" / "Mamba-xLSTM" / "results" / "runs" / "20260515_174110_algorithm_comparison_phm2012_mamba_xlstm_net_s42"
rows = [(int(r["epoch"]), float(r["val/rmse"])) for r in csv.DictReader(open(run / "csv_logs" / "version_0" / "metrics.csv")) if r["val/rmse"]]
rows = sorted(dict(rows).items())
write("g5-val-rmse-phm2012", {
    "label": "RMSE validasi Mamba-xLSTM-Net pada PHM2012",
    "values": [v for _, v in rows],
    "ticks": [[e, f"epoch {e}"] for e in range(0, len(rows), 10)],
    "xtitle": f"{len(rows)} epoch latih; RMSE dalam fraksi RUL (0 sampai 1)",
    "ymax": 0.3, "decimals": 3,
})
