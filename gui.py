"""Tkinter 界面：左边调参，右边预览（阶段一黑白图 / 阶段二字符画）。"""

from __future__ import annotations

import ctypes
import os
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageFont, ImageOps, ImageTk

from .match import (
    CHARSETS, DEFAULT_CHARSETS, PALETTES, CellLayout, GlyphBank, match_blocks, render_text_image, tiling_to_text,
)
from .silk import SilkParams, silkscreen

if sys.platform == "win32":
    # 让 Tk 按物理像素布局，否则系统在缩放显示下会把整个窗口拉伸发虚
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass

_FONT_CANDIDATES = [
    ("宋体 SimSun（等宽）", "simsun.ttc"),
    ("黑体 SimHei", "simhei.ttf"),
    ("等线 DengXian", "Deng.ttf"),
    ("微软雅黑 YaHei", "msyh.ttc"),
    ("楷体 KaiTi", "simkai.ttf"),
    ("仿宋 FangSong", "simfang.ttf"),
    ("Noto Sans SC", "NotoSansSC-VF.ttf"),
    ("Cascadia Mono（盲文/符号，无汉字）", "CascadiaMono.ttf"),
    ("Consolas（仅 ASCII）", "consola.ttf"),
]


def find_fonts() -> dict[str, str]:
    """列出本机可用的字体：显示名 -> 字体文件路径。"""
    dirs = [
        Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts",
        Path.home() / "AppData/Local/Microsoft/Windows/Fonts",
    ]
    found = {}
    for label, filename in _FONT_CANDIDATES:
        for d in dirs:
            if (d / filename).exists():
                found[label] = str(d / filename)
                break
    return found


class ImageViewer(tk.Canvas):
    """可缩放、可拖动的图片画布。"""

    def __init__(self, master, **kw):
        super().__init__(master, bg="#2b2b2b", highlightthickness=0, **kw)
        self.img: Image.Image | None = None
        self.scale = 1.0
        self.ox = self.oy = 0.0            # 图片左上角在画布上的位置
        self._drag: tuple[float, float] | None = None
        self._photo = None
        self.bind("<Configure>", lambda _e: self._fit())
        self.bind("<MouseWheel>", self._on_wheel)
        self.bind("<ButtonPress-1>", lambda e: setattr(self, "_drag", (e.x - self.ox, e.y - self.oy)))
        self.bind("<B1-Motion>", self._on_drag)
        self.bind("<Double-Button-1>", lambda _e: self._fit())

    def set_image(self, img: Image.Image) -> None:
        self.img = img
        self._fit()

    def _fit(self) -> None:
        if self.img is None or self.winfo_width() < 2:
            return
        self.scale = min(1.0, self.winfo_width() / self.img.width, self.winfo_height() / self.img.height)
        self.ox = (self.winfo_width() - self.img.width * self.scale) / 2
        self.oy = (self.winfo_height() - self.img.height * self.scale) / 2
        self._redraw()

    def _redraw(self) -> None:
        self.delete("all")
        if self.img is None:
            return
        x0, y0 = max(0.0, self.ox), max(0.0, self.oy)
        x1 = min(self.winfo_width(), self.ox + self.img.width * self.scale)
        y1 = min(self.winfo_height(), self.oy + self.img.height * self.scale)
        if x1 <= x0 or y1 <= y0:
            return
        # 只渲染看得见的部分，大图拖动时才不卡
        box = tuple(int(v) for v in ((x0 - self.ox) / self.scale, (y0 - self.oy) / self.scale,
                                     (x1 - self.ox) / self.scale, (y1 - self.oy) / self.scale))
        part = self.img.crop(box)
        size = (round(x1 - x0), round(y1 - y0))
        if size != part.size:
            part = part.resize(size, Image.NEAREST if self.scale >= 1 else Image.BILINEAR)
        self._photo = ImageTk.PhotoImage(part)
        self.create_image(x0, y0, anchor="nw", image=self._photo)

    def _on_wheel(self, e: tk.Event) -> None:
        if self.img is None:
            return
        new = min(8.0, max(0.05, self.scale * 1.15 ** (e.delta / 120)))
        self.ox = e.x - (e.x - self.ox) * new / self.scale
        self.oy = e.y - (e.y - self.oy) * new / self.scale
        self.scale = new
        self._redraw()

    def _on_drag(self, e: tk.Event) -> None:
        if self._drag is None:
            return
        self.ox, self.oy = e.x - self._drag[0], e.y - self._drag[1]
        self._redraw()


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("丝印字符画生成器")
        # 下面的尺寸都按 96 DPI 写，再乘上系统显示缩放 k
        self.k = k = self.winfo_fpixels("1i") / 96.0
        self.tk.call("tk", "scaling", self.winfo_fpixels("1i") / 72.0)
        sw, sh = self.winfo_screenwidth() / k, self.winfo_screenheight() / k
        w, h = min(1400, sw - 60), min(860, sh - 90)
        self.geometry(f"{int(w * k)}x{int(h * k)}+{int((sw - w) * k / 2)}+{int((sh - h) * k / 2)}")
        self.minsize(int(960 * k), int(640 * k))
        self.fonts = find_fonts()

        self.src: Image.Image | None = None
        self.silk = None
        self.result: Image.Image | None = None
        self.text = ""
        self.bank: GlyphBank | None = None
        self.bank_key = None
        self._pending = None

        self.v_file = tk.StringVar(value="未选择图片")
        self.v_lines = tk.BooleanVar(value=True)
        self.v_edge = tk.DoubleVar(value=0.08)
        self.v_width = tk.IntVar(value=2)
        self.v_levels = tk.IntVar(value=3)
        self.v_shadow = tk.DoubleVar(value=0.40)
        self.v_strength = tk.DoubleVar(value=1.0)
        self.v_blur = tk.DoubleVar(value=1.0)
        self.v_invert = tk.BooleanVar(value=False)
        self.v_cell = tk.IntVar(value=24)
        self.v_square = tk.BooleanVar(value=True)
        self.v_font = tk.StringVar(value=next(iter(self.fonts), ""))
        self.v_charset = {name: tk.BooleanVar(value=name in DEFAULT_CHARSETS) for name in CHARSETS}
        self.v_bias = tk.DoubleVar(value=0.0)
        self.v_blank = tk.DoubleVar(value=0.03)
        self.v_max_side = tk.IntVar(value=1600)
        self.v_palette = tk.StringVar(value=next(iter(PALETTES)))
        self.v_status = tk.StringVar(value="打开一张 jpg / png 开始")

        self._build()

    def _build(self) -> None:
        ttk.Label(self, textvariable=self.v_status, relief="sunken", anchor="w", padding=(6, 2)).pack(side="bottom", fill="x")

        left = ttk.Frame(self, padding=8)
        left.pack(side="left", fill="y")
        right = ttk.Frame(self, padding=(0, 8, 8, 0))
        right.pack(side="right", fill="both", expand=True)

        ttk.Button(left, text="打开图片…", command=self._open_image).pack(fill="x")
        ttk.Label(left, textvariable=self.v_file, width=36).pack(anchor="w", pady=(2, 8))

        s1 = self._section(left, "① 线条与阴影")
        ttk.Checkbutton(s1, text="提取线条", variable=self.v_lines, command=self._on_param).grid(row=0, column=0, sticky="w")
        ttk.Checkbutton(s1, text="反相输入", variable=self.v_invert, command=self._on_param).grid(row=0, column=1, sticky="w")
        self._slider(s1, 1, "边缘阈值", self.v_edge, 0.01, 0.40, 0.005, "{:.3f}")
        self._slider(s1, 2, "线条粗细", self.v_width, 1, 9, 1, "{:d}")
        self._slider(s1, 3, "阴影层数", self.v_levels, 0, 6, 1, "{:d}")
        self._slider(s1, 4, "阴影起点", self.v_shadow, 0.05, 1.0, 0.01, "{:.2f}")
        self._slider(s1, 5, "阴影浓度", self.v_strength, 0.1, 1.0, 0.05, "{:.2f}")
        self._slider(s1, 6, "降噪模糊", self.v_blur, 0.0, 6.0, 0.1, "{:.1f}")

        s2 = self._section(left, "② 字符匹配")
        self._slider(s2, 0, "块高度 px", self.v_cell, 8, 64, 2, "{:d}")
        ttk.Label(s2, text="字体").grid(row=1, column=0, sticky="w")
        self._combo(s2, 1, self.v_font, list(self.fonts))
        ttk.Checkbutton(s2, text="全角方格（文本在任何软件里都对齐）", variable=self.v_square,
                        command=self._on_square).grid(row=2, column=0, columnspan=3, sticky="w")
        for i, name in enumerate(CHARSETS):
            ttk.Checkbutton(s2, text=name, variable=self.v_charset[name]).grid(row=3 + i // 3, column=i % 3, sticky="w")
        row = 3 + (len(CHARSETS) + 2) // 3
        self.bias_scale = self._slider(s2, row, "全角偏好", self.v_bias, -1.0, 1.0, 0.05, "{:+.2f}")
        self.bias_scale.config(state="disabled")
        self._slider(s2, row + 1, "留白阈值", self.v_blank, 0.0, 0.2, 0.005, "{:.3f}")

        s3 = self._section(left, "输出")
        self._slider(s3, 0, "最大边长", self.v_max_side, 400, 4000, 100, "{:d}")
        ttk.Label(s3, text="配色").grid(row=1, column=0, sticky="w")
        self._combo(s3, 1, self.v_palette, list(PALETTES))

        ttk.Button(left, text="生成字符画", command=self._generate).pack(fill="x", pady=(4, 4))
        row = ttk.Frame(left)
        row.pack(fill="x")
        ttk.Button(row, text="保存 PNG", command=self._save_png).pack(side="left", expand=True, fill="x", padx=(0, 2))
        ttk.Button(row, text="保存 TXT", command=self._save_txt).pack(side="left", expand=True, fill="x", padx=(2, 0))

        self.tabs = ttk.Notebook(right)
        self.view_bw = ImageViewer(self.tabs)
        self.view_art = ImageViewer(self.tabs)
        self.tabs.add(self.view_bw, text=" ① 线条与阴影 ")
        self.tabs.add(self.view_art, text=" ② 字符画 ")
        self.tabs.pack(fill="both", expand=True)
        ttk.Label(right, text="滚轮缩放 · 拖动平移 · 双击适应窗口", anchor="e").pack(fill="x")

    def _section(self, parent, title: str) -> ttk.LabelFrame:
        frame = ttk.LabelFrame(parent, text=title, padding=(8, 4))
        frame.pack(fill="x", pady=(0, 6))
        frame.columnconfigure(1, weight=1)
        return frame

    def _slider(self, parent, row: int, label: str, var, lo, hi, step, fmt: str) -> tk.Scale:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=1)
        scale = tk.Scale(parent, variable=var, from_=lo, to=hi, resolution=step, orient="horizontal", showvalue=False,
                         length=int(170 * self.k), sliderlength=int(14 * self.k), command=self._on_param)
        scale.grid(row=row, column=1, sticky="ew", padx=4)
        value = ttk.Label(parent, text=fmt.format(var.get()), width=6, anchor="e")
        value.grid(row=row, column=2, sticky="e")
        var.trace_add("write", lambda *_a: value.config(text=fmt.format(var.get())))
        return scale

    def _combo(self, parent, row: int, var, values: list[str]) -> None:
        ttk.Combobox(parent, textvariable=var, values=values, state="readonly", width=20).grid(
            row=row, column=1, columnspan=2, sticky="ew", padx=4, pady=2)

    def _progress(self, label: str):
        def report(frac: float) -> None:
            self.v_status.set(f"{label}… {min(100, int(frac * 100))}%")
            self.update_idletasks()

        return report

    def _open_image(self) -> None:
        path = filedialog.askopenfilename(
            title="选择图片",
            filetypes=[("图片", "*.jpg *.jpeg *.png *.bmp *.webp"), ("所有文件", "*.*")],
        )
        if not path:
            return
        try:
            self.src = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        except Exception as exc:
            messagebox.showerror("打不开", f"无法读取图片：\n{exc}")
            return
        self.v_file.set(Path(path).name)
        self.result = None
        self.text = ""
        self._refresh_stage1()

    def _on_param(self, *_args) -> None:
        if self.src is None:
            return
        if self._pending is not None:
            self.after_cancel(self._pending)
        self._pending = self.after(150, self._refresh_stage1)

    def _on_square(self) -> None:
        """全角方格下没有半角/全角之分，"全角偏好"滑块用不上。"""
        self.bias_scale.config(state="disabled" if self.v_square.get() else "normal")
        self._on_param()

    def _refresh_stage1(self) -> None:
        self._pending = None
        if self.src is None:
            return
        layout = CellLayout(self.v_cell.get(), square=self.v_square.get())
        w, h = self.src.size
        k = min(1.0, self.v_max_side.get() / max(w, h))
        cols = max(2, round(w * k / layout.half_w))
        rows = max(1, round(cols * layout.half_w * h / w / layout.h))
        gray = self.src.resize((cols * layout.half_w, rows * layout.h), Image.LANCZOS).convert("L")
        self.silk = silkscreen(gray, SilkParams(
            blur=self.v_blur.get(), use_lines=self.v_lines.get(), edge_thresh=self.v_edge.get(),
            line_width=self.v_width.get(), shadow_levels=self.v_levels.get(),
            shadow_thresh=self.v_shadow.get(), shadow_strength=self.v_strength.get(),
            invert=self.v_invert.get(),
        ))
        self.view_bw.set_image(Image.fromarray(255 - np.asarray(self.silk.preview())))
        stale = '（字符画已过期，点"生成字符画"更新）' if self.result is not None else ""
        unit = "列" if layout.square else "个半格列"
        self.v_status.set(f"丝印图 {gray.width}×{gray.height}：{cols} {unit} × {rows} 行{stale}")

    def _generate(self) -> None:
        if self.src is None:
            messagebox.showinfo("提示", "先打开一张图片")
            return
        if self._pending is not None:
            self.after_cancel(self._pending)
        self._refresh_stage1()

        charsets = tuple(name for name, var in self.v_charset.items() if var.get())
        font_path = self.fonts.get(self.v_font.get())
        if not charsets or font_path is None:
            messagebox.showinfo("提示", "至少勾选一个字符集，并选一个字体")
            return

        layout = CellLayout(self.v_cell.get(), square=self.v_square.get())
        key = (font_path, layout.h, layout.square, charsets)
        if self.bank_key != key:
            try:
                self.bank = GlyphBank(font_path, layout, charsets, progress=self._progress("渲染字符库"))
            except OSError as exc:
                messagebox.showerror("字体打不开", f"无法加载字体：\n{exc}")
                return
            self.bank_key = key

        tiling = match_blocks(
            self.silk.target(self.bank.fill_cap), layout, self.bank,
            wide_bias=self.v_bias.get(), blank_thresh=self.v_blank.get(),
            progress=self._progress("匹配字符块"),
        )
        fg, bg = PALETTES[self.v_palette.get()]
        self.result = render_text_image(tiling, layout, ImageFont.truetype(font_path, layout.h), fg, bg)
        self.text = tiling_to_text(tiling, layout, self.bank)
        self.view_art.set_image(self.result)
        self.tabs.select(self.view_art)

        n_wide = sum(1 for line in tiling.lines for _, _, span in line if span == 2)
        n_all = sum(len(line) for line in tiling.lines)
        if self.bank.unstable_left:
            note = "；所选字符宽度不稳定且没有稳定字符可换，文本可能错位"
        else:
            n_sub = sum(1 for line in tiling.lines for ch, _, _ in line if ch in self.bank.substitute)
            note = f"；文本里 {n_sub} 个字符已换成宽度稳定的等效字符" if n_sub else ""
        self.v_status.set(
            f"完成：{self.result.width}×{self.result.height}，{tiling.rows} 行，"
            f"全角字符 {n_wide} / {n_all} 个{note}"
        )

    def _save_png(self) -> None:
        if self.result is None:
            messagebox.showinfo("提示", "先生成字符画")
            return
        path = filedialog.asksaveasfilename(
            title="保存 PNG", defaultextension=".png",
            initialfile=Path(self.v_file.get()).stem + "_ascii.png",
            filetypes=[("PNG 图片", "*.png")],
        )
        if path:
            self.result.save(path)
            self.v_status.set(f"已保存 {path}")

    def _save_txt(self) -> None:
        if self.result is None:
            messagebox.showinfo("提示", "先生成字符画")
            return
        path = filedialog.asksaveasfilename(
            title="保存 TXT", defaultextension=".txt",
            initialfile=Path(self.v_file.get()).stem + "_ascii.txt",
            filetypes=[("文本文件", "*.txt")],
        )
        if path:
            Path(path).write_text(self.text, encoding="utf-8-sig")
            self.v_status.set(f"已保存 {path}")
