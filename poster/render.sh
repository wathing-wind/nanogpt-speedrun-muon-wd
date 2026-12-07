#!/usr/bin/env bash
# Renders poster.html to poster.pdf (portrait, 90 cm x 120 cm) and a small preview PNG.
set -euo pipefail
cd "$(dirname "$0")"
python3 build_poster.py
URL="file://$PWD/poster.html"
google-chrome --headless=new --disable-gpu --no-pdf-header-footer --print-to-pdf="$PWD/poster.pdf" "$URL" 2>/dev/null
pdftoppm -r 30 -png -singlefile poster.pdf poster_preview
pdfinfo poster.pdf | grep -E "Pages|Page size"
