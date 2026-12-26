#!/bin/bash
# Install one Omarchy theme per wallpaper, or refresh them after a new render.
# Loops missing from out/ are downloaded from the latest release.
set -euo pipefail
cd "$(dirname "$0")"

release=https://github.com/Nikshay1/dither-wallpapers/releases/latest/download
mkdir -p out
for source in themes/*/; do
  name=$(basename "$source")
  theme=~/.config/omarchy/themes/$name
  if [[ ! -f out/$name.mp4 ]]; then
    echo "downloading $name"
    curl -fL --progress-bar -o "out/$name.part" "$release/$name.mp4"
    mv "out/$name.part" "out/$name.mp4"
  fi
  mkdir -p "$theme/backgrounds"
  cp "$source/colors.toml" "$theme/"
  cp "out/$name.mp4" "$theme/backgrounds/1-${name#dither-}.mp4"
  echo "installed $name"
done
echo 'Now run: omarchy theme set "Dither Halftone"'
