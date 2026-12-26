# Dither wallpapers

Eight moving dither gradients for [Omarchy](https://omarchy.org). Each one is a full theme, so the terminal, bar and window borders match the wallpaper.

![The eight patterns moving](preview.webp)

The patterns are recreated from [a post by @fromnolanx](https://x.com/fromnolanx/status/2136364819385364987). The code here is new, written with Claude.

## Install

    git clone https://github.com/Nikshay1/dither-wallpapers
    cd dither-wallpapers
    ./install.sh

This downloads about 150 MB of video. Then press Super+Ctrl+Shift+Space, type "dither" and pick one.

| Dark | Light |
|---|---|
| Dither Mosaic | Dither Dashes |
| Dither Halftone | Dither Moss |
| Dither Circuit | Dither Truchet |
| Dither Triangles | Dither Quadtree |

Not on Omarchy? The loops are plain 1920x1080 MP4 files on the [releases page](https://github.com/Nikshay1/dither-wallpapers/releases/latest). Any video wallpaper player can loop them.

## Make your own

You need Python with numpy, and ffmpeg. An NVIDIA card is used for encoding if you have one.

    ./render.py --flow 12 halftone                  # twice as fast
    ./render.py --seed 9 truchet                    # different shapes
    ./render.py --width 2560 --height 1440 mosaic   # another screen size
    ./render.py --still 5 moss                      # one PNG frame, for quick tweaks
    ./install.sh

Run `omarchy theme set` again to see the new version. The box size is `cell` at the top of each pattern in `render.py`, next to its colors. Desktop colors are in `themes/*/colors.toml`.

## How it works

Every pattern reads the same kind of noise field, bent by a second noise field so it flows. The grid never moves. Each cell looks up the field at its center and picks a color, dot size or line width. The noise repeats in time, so the last frame leads into the first.

## License

MIT
