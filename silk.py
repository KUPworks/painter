"""阶段一：把灰度图压成 PCB 丝印风格的线条 + 分层阴影。

线条来自 Sobel 梯度，阴影来自亮度分层（层数 = 1 时就是纯黑白）。两张图分开保存：
预览按满墨量画（黑白分明），匹配字符时再把阴影压到字符集画得出的密度。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter


@dataclass
class SilkParams:
    blur: float = 1.0              # 降噪模糊半径(px)
    use_lines: bool = True
    edge_thresh: float = 0.08      # Sobel 梯度阈值，越小线条越多
    line_width: int = 2            # 线条粗细(px)
    shadow_levels: int = 3         # 阴影层数，0 = 不要阴影
    shadow_thresh: float = 0.40    # 亮度低于此值开始出现阴影
    shadow_strength: float = 1.0   # 最浓一层的墨量
    invert: bool = False           # 反相输入亮度


@dataclass
class Silk:
    lines: np.ndarray    # uint8，线条处 255
    shadow: np.ndarray   # uint8，阴影分层的墨量 0~255

    def preview(self) -> Image.Image:
        """丝印预览图（墨量为 255 处画黑）。"""
        return Image.fromarray(np.maximum(self.lines, self.shadow))

    def target(self, fill_cap: float) -> Image.Image:
        """给字符匹配用的墨量图：阴影最浓只到 fill_cap（字符集画得出的最浓密度）。"""
        shadow = self.shadow.astype(np.float32) * fill_cap + 0.5
        return Image.fromarray(np.maximum(self.lines, shadow.astype(np.uint8)))


def silkscreen(gray: Image.Image, p: SilkParams) -> Silk:
    """输入灰度图，输出与它等大的线条 + 阴影两张墨量图。"""
    a = np.asarray(gray, dtype=np.uint8)
    if p.invert:
        a = 255 - a
    if p.blur > 0:
        a = np.asarray(Image.fromarray(a).filter(ImageFilter.GaussianBlur(p.blur)))
    g = a.astype(np.float32) / 255.0

    lines = np.zeros(g.shape, np.uint8)
    if p.use_lines:
        mask = _sobel_mag(g) > p.edge_thresh
        if p.line_width > 1:
            mask = _dilate(mask, p.line_width)
        lines[mask] = 255

    shadow = np.zeros(g.shape, np.uint8)
    if p.shadow_levels > 0 and p.shadow_thresh > 0:
        t = np.clip((p.shadow_thresh - g) / p.shadow_thresh, 0.0, 1.0)
        tier = np.ceil(t * p.shadow_levels) / p.shadow_levels
        shadow = (tier * p.shadow_strength * 255.0 + 0.5).astype(np.uint8)

    return Silk(lines, shadow)


def _sobel_mag(g: np.ndarray) -> np.ndarray:
    """Sobel 梯度幅值，按单位对比度的阶跃边归一化到 0~1。"""
    p = np.pad(g, 1, mode="edge")
    gx = (p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[1:-1, :-2] + p[2:, :-2])
    gy = (p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[:-2, 1:-1] + p[:-2, 2:])
    return np.hypot(gx, gy) / 8.0


def _dilate(mask: np.ndarray, width: int) -> np.ndarray:
    """把线条加粗到 width 像素：圆盘结构元，偶数宽度再叠一个 2x2 块。"""
    r = (width - 1) // 2
    disk = [(dx, dy) for dx in range(-r, r + 1) for dy in range(-r, r + 1) if dx * dx + dy * dy <= r * r + 1]
    offsets = set(disk)
    if width % 2 == 0:
        offsets |= {(dx + ax, dy + ay) for dx, dy in disk for ax in (0, 1) for ay in (0, 1)}

    h, w = mask.shape
    pad = max(max(abs(dx), abs(dy)) for dx, dy in offsets)
    padded = np.pad(mask, pad)
    out = np.zeros_like(mask)
    for dx, dy in offsets:
        out |= padded[pad - dy:pad - dy + h, pad - dx:pad - dx + w]
    return out
