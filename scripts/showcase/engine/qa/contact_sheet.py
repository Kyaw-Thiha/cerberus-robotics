"""Contact sheets: tile frames with their timestamps burnt in, for the frame-by-frame review."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/TTF/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf"


def font(size: int, bold: bool = False):
    for path in ((FONT_BOLD,) if bold else ()) + (FONT, "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def sheet(frames: list[Path], out: Path, *, cols: int = 6, tile: tuple[int, int] = (480, 540),
          title: str = "", t0: float = 0.0, step: float = 0.25) -> Path:
    if not frames:
        raise SystemExit("no frames to tile")
    tw, th = tile
    rows = (len(frames) + cols - 1) // cols
    pad, head = 6, 46
    canvas = Image.new("RGB", (cols * (tw + pad) + pad, rows * (th + pad + 24) + pad + head), (16, 18, 22))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad + 2, 12), title, font=font(24, bold=True), fill=(240, 242, 246))
    for index, frame in enumerate(frames):
        row, col = divmod(index, cols)
        x = pad + col * (tw + pad)
        y = head + pad + row * (th + pad + 24)
        with Image.open(frame) as image:
            canvas.paste(image.convert("RGB").resize((tw, th)), (x, y))
        draw.text((x + 4, y + th + 3), f"t={t0 + index * step:.2f}", font=font(20), fill=(226, 230, 236))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    return Path(out)
