"""Draw kinetica/assets/kinetica.ico and icon.png: the arm as two links and a fist.

    python -m kinetica.tools.make_icon
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parents[1] / "assets"
SIZES = (16, 24, 32, 48, 64, 128, 256)


def draw(px: int) -> Image.Image:
    n = 1024
    im = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((16, 16, n - 16, n - 16), 220, fill="#14171c")
    shoulder, elbow, fist = (270, 270), (400, 700), (740, 420)
    wide = 130 if px > 32 else 160
    d.line((shoulder, elbow), fill="#8d96a5", width=wide)
    d.line((elbow, fist), fill="#dfe4ec", width=wide)
    for (x, y), r, c in ((shoulder, 112, "#8d96a5"), (elbow, 112, "#dfe4ec"), (fist, 185, "#ff5a36")):
        d.ellipse((x - r, y - r, x + r, y + r), fill=c)
    if px > 32:
        for x, y in (shoulder, elbow):
            d.ellipse((x - 46, y - 46, x + 46, y + 46), fill="#14171c")
    return im.resize((px, px), Image.LANCZOS)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ims = [draw(s) for s in SIZES]
    ims[-1].save(OUT / "kinetica.ico", sizes=[(s, s) for s in SIZES], append_images=ims[:-1])
    ims[-1].save(OUT / "icon.png")
    print(f"Wrote {OUT / 'kinetica.ico'} and icon.png")


if __name__ == "__main__":
    main()
