"""Cards: the room card, the stack overview, the end card and the comparison labels."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from .beats import _wrap

from ..engine.style import Style, _blend_rect, _round_rect, ease_out, window_alpha


class FloorPlan:
    """House outline from the occupancy grid, the current room highlighted, a dot for the robot."""

    def __init__(self, path: Path):
        data = np.load(path, allow_pickle=True)
        self.grid = np.asarray(data["grid"])
        self.labels = np.asarray(data["labels"])
        self.names = [str(name) for name in data["names"]]
        self.origin = tuple(float(v) for v in data["origin_xy"])
        self.res = float(data["resolution_m"])

    def room_index(self, room_name: str) -> int:
        return self.names.index(room_name) if room_name in self.names else -1

    def draw(self, canvas: Image.Image, box: tuple[int, int, int, int], room_name: str, robot_xy, style: Style) -> None:
        x, y, w, h = box
        occupied = np.nonzero(self.grid != 0)
        row0, row1 = int(occupied[0].min()), int(occupied[0].max())
        col0, col1 = int(occupied[1].min()), int(occupied[1].max())
        rows, cols = row1 - row0 + 1, col1 - col0 + 1
        scale = min(w / cols, h / rows)
        off_x = x + (w - cols * scale) / 2.0
        off_y = y + (h - rows * scale) / 2.0
        draw = ImageDraw.Draw(canvas)
        wall = style.colour("text_faint", 150)
        room = style.colour("accent", 120)
        index = self.room_index(room_name)
        rows_ix, cols_ix = np.nonzero(self.grid != 0)
        for row, col in zip(rows_ix, cols_ix):
            px = off_x + (col - col0) * scale
            py = off_y + (rows - (row - row0)) * scale
            draw.rectangle([px, py, px + scale, py + scale], fill=wall)
        if index >= 0:
            rows_ix, cols_ix = np.nonzero(self.labels == index)
            for row, col in zip(rows_ix, cols_ix):
                px = off_x + (col - col0) * scale
                py = off_y + (rows - (row - row0)) * scale
                draw.rectangle([px, py, px + scale, py + scale], fill=room)
        if robot_xy is not None:
            col = (robot_xy[0] - self.origin[0]) / self.res
            row = (robot_xy[1] - self.origin[1]) / self.res
            px = off_x + (col - col0) * scale
            py = off_y + (rows - (row - row0)) * scale
            r = max(3.0, scale * 1.6)
            draw.ellipse([px - r, py - r, px + r, py + r], fill=style.colour("blue", 255))


def room_card(style: Style, copy: dict, plan: FloorPlan | None, room_key: str, robot_xy, t: float,
              start: float = 0.0) -> Image.Image | None:
    """Lower-third style card in the top-left of the render half, below the panel caption line."""
    conf = style["room_card"]
    alpha = window_alpha(t, start, conf["hold_s"], conf["fade_in_s"], conf["fade_out_s"])
    if alpha <= 0.01:
        return None
    text = copy["rooms"][room_key]
    rise = int(conf["rise_px"] * (1.0 - ease_out(min(1.0, max(0.0, (t - start) / max(conf["fade_in_s"], 1e-6))))))
    card = Image.new("RGBA", (conf["width"], conf["height"]), (0, 0, 0, 0))
    draw = ImageDraw.Draw(card)
    bg = (*style.colour("card_bg")[:3], int(style["colours"]["card_alpha"] * alpha))
    _round_rect(draw, (0, 0, conf["width"] - 1, conf["height"] - 1), conf["radius"], fill=bg)
    _blend_rect(card, (0, 0, 5, conf["height"]), (*style.colour("accent")[:3], int(235 * alpha)))
    pad = conf["pad"]
    thumb = conf["thumb_size"]
    draw.text((pad + 12, pad - 2), text["line1"], font=style.font(conf["line1_size"], conf["line1_bold"]),
              fill=(*style.colour("text")[:3], int(255 * alpha)))
    draw.text((pad + 12, pad + conf["line1_size"] + 16), text["line2"],
              font=style.font(conf["line2_size"]), fill=(*style.colour("text_dim")[:3], int(255 * alpha)))
    if plan is not None:
        box = (conf["width"] - pad - thumb, pad, thumb, conf["height"] - 2 * pad)
        thumb_layer = Image.new("RGBA", (thumb, conf["height"] - 2 * pad), (*style.colour("panel_bg")[:3], int(150 * alpha)))
        plan.draw(thumb_layer, (6, 6, thumb - 12, conf["height"] - 2 * pad - 12),
                  copy["rooms"][room_key]["plan_name"], robot_xy, style)
        card.alpha_composite(thumb_layer, (box[0], box[1]))
        draw.rectangle([box[0], box[1], box[0] + thumb - 1, box[1] + box[3] - 1],
                       outline=(*style.colour("text_faint")[:3], int(120 * alpha)), width=conf["thumb_border"])
    return card, rise


def stack_overview(style: Style, copy: dict, t: float, size: tuple[int, int]) -> Image.Image:
    """Full-frame card: the six component blocks light up one at a time, subtitle underneath."""
    conf = style["overview"]
    width, height = size
    card = Image.new("RGBA", (width, height), (*style.colour("panel_bg")[:3], conf["bg_alpha"]))
    draw = ImageDraw.Draw(card)
    title = copy["title"]["title"]
    tw = draw.textlength(title, font=style.font(conf["title_size"], True))
    draw.text(((width - tw) / 2, 150), title, font=style.font(conf["title_size"], True), fill=style.colour("text"))
    subtitle = copy["stack"]["subtitle"]
    sw = draw.textlength(subtitle, font=style.font(conf["subtitle_size"]))
    draw.text(((width - sw) / 2, 244), subtitle, font=style.font(conf["subtitle_size"]),
              fill=style.colour("text_dim"))
    blocks = copy["stack"]["blocks"]
    cols = conf["grid_cols"]
    rows = (len(blocks) + cols - 1) // cols
    grid_w = cols * conf["block_w"] + (cols - 1) * conf["block_gap"]
    grid_h = rows * conf["block_h"] + (rows - 1) * conf["block_gap"]
    left0 = (width - grid_w) / 2
    top0 = conf["grid_top"]
    for index, name in enumerate(blocks):
        row, col = divmod(index, cols)
        left = int(left0 + col * (conf["block_w"] + conf["block_gap"]))
        top = int(top0 + row * (conf["block_h"] + conf["block_gap"]))
        lit_at = 0.35 + index * conf["between_s"]
        progress = ease_out((t - lit_at) / max(conf["light_on_s"], 1e-6)) if t >= lit_at else 0.0
        border = (*style.colour("text_faint")[:3], 150)
        fill = (*style.colour("card_bg")[:3], 210)
        if progress > 0.0:
            mix = int(215 * progress)
            fill = (*style.colour("accent")[:3], mix)
            border = (*style.colour("accent_soft")[:3], 255)
        draw.rounded_rectangle([left, top, left + conf["block_w"], top + conf["block_h"]], radius=12,
                               fill=fill, outline=border, width=2)
        font = style.font(conf["block_size"], True)
        text_w = draw.textlength(name, font=font)
        text_colour = style.colour("card_bg") if progress > 0.55 else style.colour("text")
        draw.text((left + (conf["block_w"] - text_w) / 2, top + (conf["block_h"] - conf["block_size"]) / 2 - 6),
                  name, font=font, fill=text_colour)
    _ = grid_h
    return card


def end_card(style: Style, copy: dict, size: tuple[int, int]) -> Image.Image:
    conf = style["end_card"]
    width, height = size
    card = Image.new("RGBA", (width, height), (*style.colour("panel_bg")[:3], 255))
    draw = ImageDraw.Draw(card)
    items = [(copy["end_card"]["title"], conf["title_size"], True, style.colour("text")),
             (copy["end_card"]["line1"], conf["line_size"], False, style.colour("text_dim")),
             (copy["end_card"]["line2"], conf["line_size"], False, style.colour("text_faint"))]
    total = sum(size_i for _, size_i, _, _ in items) + conf["gap"] * (len(items) - 1)
    y = int((height - total) / 2)
    for text, size_i, bold, colour in items:
        font = style.font(size_i, bold)
        tw = draw.textlength(text, font=font)
        draw.text(((width - tw) / 2, y), text, font=font, fill=colour)
        y += size_i + conf["gap"]
    return card


def comparison_labels(style: Style, copy: dict, t: float, duration: float, size: tuple[int, int]) -> Image.Image:
    """Left and right panel labels at the top, the caption at the bottom, a thin divider between the halves."""
    conf = style["comparison"]
    width, height = size
    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    fade = window_alpha(t, 0.0, max(duration - 0.8, 0.2), 0.4, 0.4)
    if fade <= 0.01:
        return layer
    alpha = int(255 * fade)
    for text, x in ((copy["comparison"]["left_label"], conf["caption_margin"]),
                    (copy["comparison"]["right_label"], width // 2 + conf["caption_margin"])):
        font = style.font(conf["label_size"], True)
        tw = draw.textlength(text, font=font)
        box = (x - 12, conf["label_y"] - 8, x + tw + 12, conf["label_y"] + conf["label_size"] + 12)
        _blend_rect(layer, box, (*style.colour("card_bg")[:3], int(165 * fade)))
        draw.text((x, conf["label_y"]), text, font=font, fill=(*style.colour("text")[:3], alpha))
    caption = copy["comparison"]["caption"]
    font = style.font(conf["caption_size"])
    max_width = width - 2 * conf["caption_margin"] - 40
    lines = _wrap(draw, caption, font, max_width)
    line_h = int(conf["caption_size"] * 1.25)
    total_h = line_h * len(lines)
    top = conf["caption_y"] - (total_h - line_h)
    # the divider stops above the caption band so it cannot cut through the text
    _blend_rect(layer, (width // 2 - conf["divider_w"] // 2, 0, width // 2 + conf["divider_w"] // 2, top - 16),
                (*style.colour("blue")[:3], int(70 * fade)))
    widest = max(draw.textlength(line, font=font) for line in lines)
    left = int((width - widest) / 2)
    _blend_rect(layer, (left - 20, top - 8, left + widest + 20, top + total_h + 12),
                (*style.colour("card_bg")[:3], int(185 * fade)))
    for index, line in enumerate(lines):
        line_w = draw.textlength(line, font=font)
        draw.text(((width - line_w) / 2, top + index * line_h), line, font=font,
                  fill=(*style.colour("text")[:3], alpha))
    return layer
