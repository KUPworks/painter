"""阶段二：用字符位图去匹配墨量图的每个字符块。

两种排版：
- 全角方格（square=True）：每个字符占一个 h×h 的方格，ASCII 换成全角形式。导出的文本里
  每个字符在任何字体、任何软件里都恰好占一格，所以不会错位。
- 半角紧凑（square=False）：网格以"半格"为单位，ASCII 占 1 个半格（宽 = 块高/2），
  CJK 等全角字符占 2 个半格。每行用动态规划在两种铺法之间挑总误差最小的。
  字符更紧凑，但文本依赖"半角恰好是全角一半"的等宽字体。
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

CHARSETS: dict[str, list[tuple[int, int]]] = {
    "ASCII": [(0x20, 0x7E)],
    "CJK 统一汉字": [(0x4E00, 0x9FFF)],
    "CJK 扩展A": [(0x3400, 0x4DBF)],
    "全角标点": [(0x3000, 0x303F), (0xFF01, 0xFF5E)],
    "假名": [(0x3040, 0x30FF)],
    "谚文": [(0xAC00, 0xD7A3)],
    "方块灰度": [(0x2580, 0x259F)],
    "制表符": [(0x2500, 0x257F)],
    "几何图形": [(0x25A0, 0x25FF)],
    "盲文点阵": [(0x2800, 0x28FF)],
    "拉丁补充": [(0x00A1, 0x00FF)],
    "部首": [(0x2E80, 0x2FDF)],
}
DEFAULT_CHARSETS = ("ASCII", "CJK 统一汉字", "CJK 扩展A", "全角标点", "假名", "谚文")

PALETTES: dict[str, tuple[tuple[int, int, int], tuple[int, int, int]]] = {
    "丝印白 / 黑底": ((238, 238, 232), (12, 14, 13)),
    "丝印白 / PCB 绿": ((240, 240, 232), (8, 58, 40)),
    "黑字 / 白底": ((20, 20, 20), (255, 255, 255)),
}

_BLANKS = (" ", "\u3000")

# 匹配前把块和字符位图都轻微模糊一下，笔画错开一两个像素的字符也能被选中
_MATCH_SIGMA = 0.05


class CellLayout:
    """字符块几何：块高 h；半角模式下半格宽 h/2，全角方格模式下每格都是 h×h。"""

    def __init__(self, cell_h: int, square: bool = False):
        self.h = cell_h
        self.square = square
        self.half_w = cell_h if square else cell_h // 2
        self.baseline = round(cell_h * 0.88)

    def origin(self, font: ImageFont.FreeTypeFont, ch: str, x: int, y: int, span: int) -> tuple[int, int]:
        """字符 ch 画进 (x, y) 处、占 span 个半格的块里时的落笔点（左基线锚点）。"""
        return round(x + (span * self.half_w - font.getlength(ch)) / 2), y + self.baseline


class GlyphBank:
    """把字符集渲染成与最终输出完全一致的位图，供块匹配使用。

    字形位图相同的字符只保留一个；字体里缺的字（渲染成缺字框）直接剔除。
    """

    def __init__(
        self,
        font_path: str,
        layout: CellLayout,
        charsets: tuple[str, ...],
        progress: Callable[[float], None] | None = None,
    ):
        self.layout = layout
        font = ImageFont.truetype(font_path, layout.h)
        sigma = max(0.5, layout.h * _MATCH_SIGMA)

        notdef = {self._key(font, chr(cp)) for cp in (0xFFFF, 0xE000, 0x0378)}
        blank = "\u3000" if layout.square else " "
        seen = {(1, bytes(layout.h * layout.half_w))}   # 空白固定占窄字符第 0 位
        narrow: list[str] = [blank]
        wide: list[str] = []
        narrow_u8: list[np.ndarray] = [np.zeros((layout.h, layout.half_w), np.uint8)]
        wide_u8: list[np.ndarray] = []
        narrow_adv: list[float] = [0.0]
        wide_adv: list[float] = []
        canvases = {span: Image.new("L", (span * layout.half_w, layout.h)) for span in (1, 2)}
        draws = {span: ImageDraw.Draw(img) for span, img in canvases.items()}

        total = sum(hi - lo + 1 for name in charsets for lo, hi in CHARSETS[name])
        done = 0
        for name in charsets:
            for lo, hi in CHARSETS[name]:
                for cp in range(lo, hi + 1):
                    ch = chr(cp)
                    if layout.square and 0x20 <= cp <= 0x7E:
                        ch = chr(0x3000 if cp == 0x20 else cp + 0xFEE0)   # 全角形式
                    adv = font.getlength(ch)
                    span, arr = self._raster(font, ch, adv, canvases, draws)
                    raw = arr.tobytes()
                    key = (span, raw)
                    if key not in seen and key not in notdef and arr.any():
                        seen.add(key)
                        size = (span * layout.half_w, layout.h)
                        blurred = Image.frombytes("L", size, raw).filter(ImageFilter.GaussianBlur(sigma))
                        if span == 2:
                            wide.append(ch)
                            wide_u8.append(np.asarray(blurred))
                            wide_adv.append(adv)
                        else:
                            narrow.append(ch)
                            narrow_u8.append(np.asarray(blurred))
                            narrow_adv.append(adv)
                    done += 1
                    if progress and done % 4096 == 0:
                        progress(done / total)

        self.narrow = narrow
        self.wide = wide
        self.narrow_u8 = np.stack(narrow_u8).reshape(len(narrow_u8), -1)
        self.wide_u8 = np.stack(wide_u8).reshape(len(wide_u8), -1) if wide_u8 else None
        self.narrow_norm2 = _norm2(self.narrow_u8)
        self.wide_norm2 = _norm2(self.wide_u8) if self.wide_u8 is not None else None
        self.narrow_adv = np.array(narrow_adv)
        self.wide_adv = np.array(wide_adv)

        # 阴影最浓能画到多密：取最浓 0.5% 字符覆盖率的中位数，躲开 〓 这类实心块
        cover = (self.wide_u8 if self.wide_u8 is not None else self.narrow_u8).mean(axis=1) / 255.0
        self.fill_cap = float(np.median(np.sort(cover)[-max(1, len(cover) // 200):]))
        self.substitute, self.unstable_left = self._substitutions()

    def _substitutions(self) -> tuple[dict[str, str], bool]:
        """给文本导出准备替换表。

        歧义宽度和中性宽度的字符在不同字体里可能占一格或两格，导出文本时换成同一格宽里
        位图最接近的稳定字符。稳定 = 宽度类别明确（半角 Na/H、全角 W/F）且字体里的实际字宽
        与之一致。空白保持空白，有笔画的字符不会被换成空白。返回 (替换表, 是否还有换不掉的)。
        """
        table: dict[str, str] = {}
        left = False
        groups = [(self.narrow, self.narrow_u8, self.narrow_norm2, self.narrow_adv)]
        if self.wide_u8 is not None:
            groups.append((self.wide, self.wide_u8, self.wide_norm2, self.wide_adv))
        for chars, u8, norm2, adv in groups:
            eaw = [unicodedata.east_asian_width(c) for c in chars]
            wide_fit = adv > 0.75 * self.layout.h
            stable = np.array([w in "WF" for w in eaw]) & wide_fit
            if not self.layout.square:
                stable |= np.array([w in "NaH" for w in eaw]) & ~wide_fit
            blank = np.array([c in _BLANKS for c in chars])
            unstable, ok = np.flatnonzero(~stable & ~blank), np.flatnonzero(stable & ~blank)
            if not len(unstable):
                continue
            if not len(ok):
                left = True
                continue
            _, idx = _best_match(u8[unstable].astype(np.float32) / 255.0, u8[ok], norm2[ok])
            table.update({chars[u]: chars[ok[j]] for u, j in zip(unstable, idx)})
        return table, left

    def _raster(self, font, ch: str, adv: float, canvases, draws) -> tuple[int, np.ndarray]:
        """把 ch 渲染进它的块里，返回 (占半格数, 位图)。位图是画布的视图，下次绘制就会被覆盖。"""
        layout = self.layout
        span = 1 if layout.square or adv <= 0.75 * layout.h else 2
        img, draw = canvases[span], draws[span]
        draw.rectangle((0, 0, img.width, img.height), fill=0)
        draw.text(layout.origin(font, ch, 0, 0, span), ch, font=font, fill=255, anchor="ls")
        return span, np.asarray(img)

    def _key(self, font, ch: str) -> tuple[int, bytes]:
        canvases = {span: Image.new("L", (span * self.layout.half_w, self.layout.h)) for span in (1, 2)}
        draws = {span: ImageDraw.Draw(img) for span, img in canvases.items()}
        span, arr = self._raster(font, ch, font.getlength(ch), canvases, draws)
        return span, arr.tobytes()


@dataclass
class Tiling:
    rows: int
    cols: int                       # 半格列数
    lines: list[list[tuple[str, int, int]]]   # 每行 [(字符, 起始半格列, 占半格数)]


def match_blocks(
    ink: Image.Image,
    layout: CellLayout,
    bank: GlyphBank,
    wide_bias: float = 0.0,
    blank_thresh: float = 0.03,
    progress: Callable[[float], None] | None = None,
) -> Tiling:
    """为墨量图的每个块挑字符。wide_bias > 0 偏向全角字符，< 0 偏向 ASCII。"""
    rows, cols = ink.size[1] // layout.h, ink.size[0] // layout.half_w
    t = np.asarray(ink.filter(ImageFilter.GaussianBlur(max(0.5, layout.h * _MATCH_SIGMA))), dtype=np.float32) / 255.0
    nb = t.reshape(rows, layout.h, cols, layout.half_w).transpose(0, 2, 1, 3)
    nb_flat = nb.reshape(rows * cols, -1)

    n_cost, n_idx = _best_match(nb_flat, bank.narrow_u8, bank.narrow_norm2)
    if progress:
        progress(0.3)
    blank = nb_flat.mean(axis=1) < blank_thresh
    n_cost[blank] = 0.0
    n_idx[blank] = 0

    if bank.wide_u8 is not None and cols >= 2:
        wb = np.concatenate([nb[:, :-1], nb[:, 1:]], axis=3).reshape(rows * (cols - 1), -1)
        w_cost, w_idx = _best_match(wb, bank.wide_u8, bank.wide_norm2, progress, 0.3)
        w_cost[wb.mean(axis=1) < blank_thresh] = np.inf
    else:
        w_cost = w_idx = None

    # 全角块面积是半格块的两倍，偏差按像素计
    penalty = -wide_bias * 0.03 * layout.h * layout.h
    lines = []
    for r in range(rows):
        nc = n_cost[r * cols:(r + 1) * cols].tolist()
        wc = w_cost[r * (cols - 1):(r + 1) * (cols - 1)].tolist() if w_cost is not None else None
        # 从右往左递推：total[i] = 第 i 个半格起这一行剩余部分的最小总误差
        total = [0.0] * (cols + 1)
        take_wide = [False] * cols
        for i in range(cols - 1, -1, -1):
            best, wide = nc[i] + total[i + 1], False
            if wc is not None and i + 1 < cols:
                cand = wc[i] + penalty + total[i + 2]
                if cand < best:
                    best, wide = cand, True
            total[i], take_wide[i] = best, wide

        line = []
        i = 0
        while i < cols:
            if take_wide[i]:
                line.append((bank.wide[w_idx[r * (cols - 1) + i]], i, 2))
                i += 2
            else:
                line.append((bank.narrow[n_idx[r * cols + i]], i, 1))
                i += 1
        lines.append(line)
    return Tiling(rows, cols, lines)


def render_text_image(
    tiling: Tiling,
    layout: CellLayout,
    font: ImageFont.FreeTypeFont,
    fg: tuple[int, int, int],
    bg: tuple[int, int, int],
) -> Image.Image:
    img = Image.new("RGB", (tiling.cols * layout.half_w, tiling.rows * layout.h), bg)
    draw = ImageDraw.Draw(img)
    for r, line in enumerate(tiling.lines):
        for ch, i, span in line:
            if ch not in _BLANKS:
                x, y = layout.origin(font, ch, i * layout.half_w, r * layout.h, span)
                draw.text((x, y), ch, font=font, fill=fg, anchor="ls")
    return img


def tiling_to_text(tiling: Tiling, layout: CellLayout, bank: GlyphBank) -> str:
    """导出纯文本。

    宽度不固定的字符换成形状最接近的稳定字符；半角紧凑模式下半角字符后补一个空格，
    让它在等宽字体里和全角字符对齐。全角方格模式下每个字符本来就占一格，不用补。
    """
    pad = "" if layout.square else " "
    out = ["".join(bank.substitute.get(ch, ch) + pad * (2 - span) for ch, _, span in line).rstrip()
           for line in tiling.lines]
    return "\n".join(out) + "\n"


def _norm2(u8: np.ndarray) -> np.ndarray:
    g = u8.reshape(len(u8), -1).astype(np.float32) / 255.0
    return np.einsum("ij,ij->i", g, g)


def _best_match(
    blocks: np.ndarray,
    glyphs_u8: np.ndarray,
    glyph_norm2: np.ndarray,
    progress: Callable[[float], None] | None = None,
    base: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """对每个块找平方误差最小的字符位图，返回 (最小误差, 字符下标)。"""
    n = blocks.shape[0]
    t2 = np.einsum("ij,ij->i", blocks, blocks)
    best = np.full(n, np.inf, np.float32)
    arg = np.zeros(n, np.int64)
    step = max(32, 8_000_000 // max(n, blocks.shape[1]))
    for a in range(0, glyphs_u8.shape[0], step):
        g = glyphs_u8[a:a + step].astype(np.float32) / 255.0
        d = t2[:, None] - 2.0 * (blocks @ g.T) + glyph_norm2[None, a:a + step]
        idx = d.argmin(axis=1)
        val = d[np.arange(n), idx]
        better = val < best
        best[better] = val[better]
        arg[better] = idx[better] + a
        if progress:
            progress(base + (1.0 - base) * min(1.0, (a + step) / glyphs_u8.shape[0]))
    return best, arg
