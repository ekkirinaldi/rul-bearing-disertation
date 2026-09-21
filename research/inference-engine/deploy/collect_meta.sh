#!/usr/bin/env bash
# Assemble the metadata the dashboard needs when no model weights are shipped.
#
# The accuracy and BPFx panels, the HI feature names and the SKF transfer note
# are read from the run configs and the BPFx results, not from the checkpoints.
# That is 312 KB in total, against 46 MB of weights that replay never loads.
#
# Usage: deploy/collect_meta.sh [DEST]    (default: ./meta)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RESEARCH="$(cd "${HERE}/.." && pwd)"
DEST="${1:-${HERE}/meta}"

RUNS=(
  "20260515_174110_algorithm_comparison_phm2012_mamba_xlstm_net_s42"
  "20260611_104213_algorithm_comparison_xjtusy_mamba_xlstm_net_s42"
)

rm -rf "${DEST}"
for run in "${RUNS[@]}"; do
  src="${RESEARCH}/Mamba-xLSTM/results/runs/${run}"
  dst="${DEST}/Mamba-xLSTM/results/runs/${run}"
  mkdir -p "${dst}"
  for f in config.yaml hi_scaler.json summary.json; do
    [ -f "${src}/${f}" ] && cp "${src}/${f}" "${dst}/${f}"
  done
done

mkdir -p "${DEST}/Mamba-xLSTM/results/bpfx_mapping"
cp "${RESEARCH}"/Mamba-xLSTM/results/bpfx_mapping/*.json "${DEST}/Mamba-xLSTM/results/bpfx_mapping/"

echo "metadata collected in ${DEST} ($(du -sh "${DEST}" | cut -f1)); no checkpoints included"
find "${DEST}" -name "*.ckpt" -print -quit | grep -q . && { echo "ERROR: weights leaked into the bundle" >&2; exit 1; } || true
