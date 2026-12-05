#!/bin/bash
# Optional: build a standalone FastBio.app (no Python needed on the demo Mac). Run on a Mac from the project folder.
set -e
pip install pyinstaller
pyinstaller --noconfirm --windowed --name FastBio --add-data "static:static" app.py
echo "Built dist/FastBio.app"
