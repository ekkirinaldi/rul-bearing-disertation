#!/usr/bin/env bash
# Build a booklet: Markdown -> HTML (MathML) -> PDF (A5) and DOCX.
# Usage: [TOC=0] ./build.sh [source.md] [output-basename]
set -euo pipefail
cd "$(dirname "$0")"

SRC=${1:-booklet-algoritma.md}
OUT=${2:-Booklet-Algoritma-Sidang}
CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

TOC_ARGS=(--toc --toc-depth=2)
[ "${TOC:-1}" = 0 ] && TOC_ARGS=()

pandoc "$SRC" -s --mathml ${TOC_ARGS[@]+"${TOC_ARGS[@]}"} --css booklet.css \
  --embed-resources -o "$OUT.html"

"$CHROME" --headless=new --disable-gpu --no-pdf-header-footer \
  --print-to-pdf="$PWD/$OUT.pdf" "file://$PWD/$OUT.html" 2>/dev/null

pandoc "$SRC" -s ${TOC_ARGS[@]+"${TOC_ARGS[@]}"} -o "$OUT.docx"

echo "built: $OUT.pdf, $OUT.docx, $OUT.html"
