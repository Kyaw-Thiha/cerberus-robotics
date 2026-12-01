"""Style: config loading, colours, fonts, easing and the primitives every card uses."""
from __future__ import annotations

from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageFont


class Style:
    """Typed access to film_style.yaml, with the fonts loaded once."""

    def __init__(self, path: Path | str):
        self.data = yaml.safe_load(path.read_text(encoding="utf-8"))
        self._fonts: dict[tuple[int, bool], ImageFont.FreeTypeFont] = {}

    def __getitem__(self, key: str):
        return self.data[key]

    def colour(self, name: str, alpha: int | None = None) -> tuple[int, ...]:
        rgb = tuple(int(v) for v in self.data["colours"][name][:3])
        return rgb if alpha is None else (*rgb, int(alpha))

    def font(self, size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
        key = (int(size), bool(bold))
        if key not in self._fonts:
            name = "bold" if bold else "regular"
            path = self.data["fonts"][name]
            self._fonts[key] = ImageFont.truetype(path, int(size))
        return self._fonts[key]


def ease_out(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return 1.0 - (1.0 - t) ** 3


def window_alpha(t: float, start: float, hold: float, fade_in: float, fade_out: float) -> float:
    """1 during the hold, ramping in and out (used by the room card and the strip)."""
    if t < start or t > start + fade_in + hold + fade_out:
        return 0.0
    if t < start + fade_in:
        return ease_out((t - start) / max(fade_in, 1e-6))
    if t <= start + fade_in + hold:
        return 1.0
    return 1.0 - ease_out((t - start - fade_in - hold) / max(fade_out, 1e-6))


def _blend_rect(canvas: Image.Image, box: tuple[float, float, float, float], colour: tuple[int, ...]) -> None:
    """Fill an axis-aligned box with a colour, alpha-blended (coordinates may arrive as floats from the config)."""
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    if x1 <= x0 or y1 <= y0:
        return
    layer = Image.new("RGBA", (x1 - x0, y1 - y0), colour)
    canvas.alpha_composite(layer, (x0, y0))


def _round_rect(draw: ImageDraw.ImageDraw, box, radius, fill=None, outline=None, width=1) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)
