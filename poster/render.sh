#!/bin/bash
# Render poster/poster.drawio to poster/poster.pdf with the draw.io desktop app (headless), then to
# poster/poster.png for a quick look. PNG export of a page this large fails in headless draw.io, PDF works.
# The app is unpacked in $SCRATCH/tools/drawio (drawio-x86_64-*.AppImage --appimage-extract); the PDF is
# rasterized with PyMuPDF from a small venv given in $PDF_PYTHON.
cd "$(dirname "$0")"
drawio=$SCRATCH/tools/drawio/squashfs-root/drawio
rm -f poster.pdf
nice timeout 300 xvfb-run -a "$drawio" --no-sandbox --disable-gpu --export --format pdf \
    --output poster.pdf poster.drawio 2>&1 | grep -v -i "dbus\|zygote"
[ -f poster.pdf ] || { echo "export failed"; exit 1; }
nice "${PDF_PYTHON:-python3}" -c "
import pymupdf
page = pymupdf.open('poster.pdf')[0]
zoom = 2400 / max(page.rect.width, page.rect.height)
page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom)).save('poster.png')
print('poster.pdf', round(page.rect.width / 72 * 25.4), 'x', round(page.rect.height / 72 * 25.4), 'mm -> poster.png')"
