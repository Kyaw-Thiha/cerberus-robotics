"""Chapter strip: the six component blocks, dim except the running ones."""
from __future__ import annotations

from PIL import Image, ImageDraw

from ..engine.style import Style, _blend_rect, window_alpha

#: which stack blocks light up while a beat card is on screen (the strip follows what the card is about)
BEAT_PHASES = {
    "jeplo": ("Policy",),
    "planning": ("Planning",),
    "execution": ("Planning", "Safety"),
    "slam": ("SLAM",),
}

#: which stack blocks light up for a chapter, by panel (Kevin's mapping)
PANEL_PHASES = {
    "lidar": ("Policy",),
    "minimap": ("Planning",),
    "map": ("Planning",),
    "footprint": ("Planning",),
    "gait": ("Planning", "Safety"),
    "slam": ("SLAM",),
}


def chapter_strip(style: Style, copy: dict, phases: tuple[str, ...], t: float, x0: int, start: float = 0.0) -> Image.Image | None:
    """Thin bar at the bottom of the right panel: six blocks, inactive dim, the running phases lit."""
    conf = style["chapter_strip"]
    alpha = window_alpha(t, start, conf["hold_s"], conf["fade_in_s"], conf["fade_out_s"])
    if alpha <= 0.01:
        return None
    blocks = copy["stack"]["blocks"]
    strip = Image.new("RGBA", (conf["width"], conf["height"]), (0, 0, 0, 0))
    draw = ImageDraw.Draw(strip)
    _blend_rect(strip, (0, 0, conf["width"], conf["height"]), (*style.colour("panel_bg")[:3], int(200 * alpha)))
    width = (conf["width"] - conf["gap"] * (len(blocks) - 1)) / len(blocks)
    for index, name in enumerate(blocks):
        left = int(index * (width + conf["gap"]))
        right = int(left + width)
        active = name in phases
        if active:
            _blend_rect(strip, (left, 0, right, conf["height"]),
                        (*style.colour("accent")[:3], int(235 * alpha)))
            _blend_rect(strip, (left, 0, right, conf["bar_h"]), (*style.colour("text")[:3], int(220 * alpha)))
            colour = (*style.colour("card_bg")[:3], 255)
        else:
            colour = (*style.colour("text_faint")[:3], int(255 * conf["inactive_alpha"] * alpha))
        label = name.upper()
        font = style.font(conf["label_size"], True)
        tw = draw.textlength(label, font=font)
        draw.text((left + (width - tw) / 2, conf["height"] - conf["label_size"] - 12), label, font=font, fill=colour)
    return strip


# ---------------------------------------------------------------- icons (simple line art, no font glyphs)
