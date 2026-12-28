#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-or-later
# Build the standalone DirectMetal bundle and pack it for release.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1

bash tooling/pipeline/bundle.sh out/bundle-dist
NAME=$(python3 tooling/k27/plugin-name.py --header package/PianoA830/adreno830/NativeAdrenoABI.h --bundle)
python3 tooling/release/pack-enhancement-packs.py \
  --metal "out/bundle-dist/pure-direct/$NAME" \
  --dist packs
shasum -a 256 packs/directmetal.manifest.json
