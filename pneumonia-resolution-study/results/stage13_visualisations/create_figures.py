#!/usr/bin/env python3
"""Render publication figures from validated Stage 10 and Stage 12 tables.

Rendering uses the system Cairo C library through ctypes when available, and
falls back to Matplotlib (Agg/PDF) when Cairo is unavailable (e.g. on Windows).
Each figure is written as a vector PDF and 300-dpi PNG.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import ctypes.util
import json
import math
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
STAGE13 = Path(__file__).resolve().parent
STAGE10 = ROOT / "results/stage10_per_image_predictions/extraction"
STAGE12 = ROOT / "results/stage12_statistical_analysis"
FIGURES = STAGE13 / "figures"
MODELS = ("custom_cnn", "mobilenet")
RESOLUTIONS = (28, 64, 128)
CORRUPTIONS = ("gaussian_noise", "gaussian_blur", "contrast_reduction", "speckle_noise")
PAIR_COLORS = ("#2166AC", "#B2182B", "#1B7837", "#762A83", "#E08214", "#008C95")
MODEL_COLORS = {"custom_cnn": "#2166AC", "mobilenet": "#B2182B"}
RES_COLORS = {28: "#2166AC", 64: "#E08214", 128: "#1B7837"}
RES_MARKERS = {28: "circle", 64: "square", 128: "triangle"}
RES_DASHES = {28: (), 64: (4.0, 2.3), 128: (1.3, 1.8)}
MODEL_LABELS = {"custom_cnn": "Custom CNN", "mobilenet": "MobileNetV3-Small"}
CORRUPTION_LABELS = {
    "gaussian_noise": "Gaussian noise",
    "gaussian_blur": "Gaussian blur",
    "contrast_reduction": "Contrast reduction",
    "speckle_noise": "Speckle noise",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


class Cairo:
    """Small, direct binding to the installed Cairo drawing and export APIs."""

    def __init__(self) -> None:
        library = ctypes.util.find_library("cairo")
        if not library:
            raise RuntimeError("System Cairo library was not found.")
        self.lib = ctypes.CDLL(library)
        self._bind("cairo_pdf_surface_create", ctypes.c_void_p, ctypes.c_char_p, ctypes.c_double, ctypes.c_double)
        self._bind("cairo_image_surface_create", ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int)
        self._bind("cairo_create", ctypes.c_void_p, ctypes.c_void_p)
        self._bind("cairo_destroy", None, ctypes.c_void_p)
        self._bind("cairo_surface_destroy", None, ctypes.c_void_p)
        self._bind("cairo_surface_finish", None, ctypes.c_void_p)
        self._bind("cairo_surface_write_to_png", ctypes.c_int, ctypes.c_void_p, ctypes.c_char_p)
        self._bind("cairo_scale", None, ctypes.c_void_p, ctypes.c_double, ctypes.c_double)
        self._bind("cairo_set_source_rgb", None, ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double)
        self._bind("cairo_set_line_width", None, ctypes.c_void_p, ctypes.c_double)
        self._bind("cairo_move_to", None, ctypes.c_void_p, ctypes.c_double, ctypes.c_double)
        self._bind("cairo_line_to", None, ctypes.c_void_p, ctypes.c_double, ctypes.c_double)
        self._bind("cairo_stroke", None, ctypes.c_void_p)
        self._bind("cairo_rectangle", None, ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double)
        self._bind("cairo_fill", None, ctypes.c_void_p)
        self._bind("cairo_arc", None, ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double)
        self._bind("cairo_save", None, ctypes.c_void_p)
        self._bind("cairo_restore", None, ctypes.c_void_p)
        self._bind("cairo_translate", None, ctypes.c_void_p, ctypes.c_double, ctypes.c_double)
        self._bind("cairo_rotate", None, ctypes.c_void_p, ctypes.c_double)
        self._bind("cairo_select_font_face", None, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int)
        self._bind("cairo_set_font_size", None, ctypes.c_void_p, ctypes.c_double)
        self._bind("cairo_show_text", None, ctypes.c_void_p, ctypes.c_char_p)
        self._bind("cairo_text_extents", None, ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(TextExtents))
        self._bind("cairo_set_dash", None, ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_double)

    def _bind(self, name: str, result: Any, *args: Any) -> None:
        function = getattr(self.lib, name)
        function.restype = result
        function.argtypes = args


class TextExtents(ctypes.Structure):
    _fields_ = [(name, ctypes.c_double) for name in ("x_bearing", "y_bearing", "width", "height", "x_advance", "y_advance")]


def rgb(hex_color: str) -> tuple[float, float, float]:
    value = hex_color.lstrip("#")
    return tuple(int(value[i:i + 2], 16) / 255 for i in (0, 2, 4))  # type: ignore[return-value]


class Canvas:
    def __init__(self, cairo: Cairo, ctx: int, width: float, height: float) -> None:
        self.cairo, self.ctx, self.width, self.height = cairo, ctx, width, height

    def color(self, value: str) -> None:
        self.cairo.lib.cairo_set_source_rgb(self.ctx, *rgb(value))

    def line(self, x1: float, y1: float, x2: float, y2: float, color: str = "#222222", width: float = 0.8, dash: tuple[float, ...] = ()) -> None:
        self.color(color)
        self.cairo.lib.cairo_set_line_width(self.ctx, width)
        if dash:
            array = (ctypes.c_double * len(dash))(*dash)
            self.cairo.lib.cairo_set_dash(self.ctx, array, len(dash), 0)
        else:
            self.cairo.lib.cairo_set_dash(self.ctx, None, 0, 0)
        self.cairo.lib.cairo_move_to(self.ctx, x1, y1)
        self.cairo.lib.cairo_line_to(self.ctx, x2, y2)
        self.cairo.lib.cairo_stroke(self.ctx)
        self.cairo.lib.cairo_set_dash(self.ctx, None, 0, 0)

    def rect(self, x: float, y: float, width: float, height: float, color: str) -> None:
        self.color(color)
        self.cairo.lib.cairo_rectangle(self.ctx, x, y, width, height)
        self.cairo.lib.cairo_fill(self.ctx)

    def marker(self, kind: str, x: float, y: float, color: str, size: float = 3.0, open_marker: bool = False) -> None:
        c = self.cairo.lib
        c.cairo_set_line_width(self.ctx, 1.05)
        self.color(color)
        if kind == "circle":
            c.cairo_arc(self.ctx, x, y, size, 0, math.tau)
        elif kind == "square":
            c.cairo_rectangle(self.ctx, x - size, y - size, size * 2, size * 2)
        else:
            c.cairo_move_to(self.ctx, x, y - size * 1.15)
            c.cairo_line_to(self.ctx, x + size * 1.05, y + size)
            c.cairo_line_to(self.ctx, x - size * 1.05, y + size)
            c.cairo_line_to(self.ctx, x, y - size * 1.15)
        if open_marker:
            c.cairo_stroke(self.ctx)
        else:
            c.cairo_fill(self.ctx)

    def text(self, x: float, y: float, value: str, size: float = 8, color: str = "#222222", bold: bool = False, align: str = "left") -> None:
        c = self.cairo.lib
        self.color(color)
        c.cairo_select_font_face(self.ctx, b"DejaVu Sans", 0, 1 if bold else 0)
        c.cairo_set_font_size(self.ctx, size)
        encoded = value.encode("utf-8")
        ext = TextExtents()
        c.cairo_text_extents(self.ctx, encoded, ctypes.byref(ext))
        if align == "center":
            x -= ext.x_advance / 2
        elif align == "right":
            x -= ext.x_advance
        c.cairo_move_to(self.ctx, x, y)
        c.cairo_show_text(self.ctx, encoded)

    def rotated_text(self, x: float, y: float, value: str, size: float = 8, color: str = "#222222") -> None:
        c = self.cairo.lib
        c.cairo_save(self.ctx)
        c.cairo_translate(self.ctx, x, y)
        c.cairo_rotate(self.ctx, -math.pi / 2)
        self.text(0, 0, value, size=size, color=color, align="center")
        c.cairo_restore(self.ctx)


def open_canvas(path: Path, width: float, height: float, png: bool) -> tuple[Cairo, int, Canvas]:
    cairo = Cairo()
    if png:
        dpi = 300
        scale = dpi / 72
        surface = cairo.lib.cairo_image_surface_create(0, round(width * scale), round(height * scale))
        ctx = cairo.lib.cairo_create(surface)
        cairo.lib.cairo_scale(ctx, scale, scale)
    else:
        surface = cairo.lib.cairo_pdf_surface_create(str(path).encode(), width, height)
        ctx = cairo.lib.cairo_create(surface)
    canvas = Canvas(cairo, ctx, width, height)
    canvas.rect(0, 0, width, height, "#FFFFFF")
    return cairo, surface, canvas


def close_canvas(cairo: Cairo, surface: int, canvas: Canvas, path: Path, png: bool) -> None:
    if png:
        status = cairo.lib.cairo_surface_write_to_png(surface, str(path).encode())
        if status != 0:
            raise RuntimeError(f"Cairo PNG export failed for {path}: status {status}")
    cairo.lib.cairo_surface_finish(surface)
    cairo.lib.cairo_destroy(canvas.ctx)
    cairo.lib.cairo_surface_destroy(surface)


class MatplotlibCanvas:
    """Matplotlib fallback matching Canvas coordinates (top-left origin, points)."""

    def __init__(self, width: float, height: float) -> None:
        import matplotlib

        matplotlib.use("Agg", force=False)
        from matplotlib.figure import Figure

        self.width = width
        self.height = height
        # Match Cairo's round(pt * 300 / 72) pixel dimensions exactly (Matplotlib truncates int()).
        target_w_px = round(width * 300 / 72)
        target_h_px = round(height * 300 / 72)
        self.fig = Figure(figsize=(target_w_px / 300.0, target_h_px / 300.0), dpi=300, facecolor="#FFFFFF")
        self.ax = self.fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="#FFFFFF")
        self.ax.set_xlim(0.0, width)
        self.ax.set_ylim(height, 0.0)
        self.ax.set_axis_off()

    def line(self, x1: float, y1: float, x2: float, y2: float, color: str = "#222222", width: float = 0.8, dash: tuple[float, ...] = ()) -> None:
        linestyle: Any = "-"
        if dash:
            scaled = tuple(d / width for d in dash) if width > 0 else dash
            linestyle = (0, scaled)
        self.ax.plot([x1, x2], [y1, y2], color=color, linewidth=width, linestyle=linestyle, solid_capstyle="butt")

    def rect(self, x: float, y: float, width: float, height: float, color: str) -> None:
        from matplotlib.patches import Rectangle

        self.ax.add_patch(Rectangle((x, y), width, height, facecolor=color, edgecolor="none"))

    def marker(self, kind: str, x: float, y: float, color: str, size: float = 3.0, open_marker: bool = False) -> None:
        from matplotlib.patches import Circle, Polygon, Rectangle

        face = "none" if open_marker else color
        edge = color if open_marker else "none"
        lw = 1.05 if open_marker else 0.0
        if kind == "circle":
            patch: Any = Circle((x, y), radius=size, facecolor=face, edgecolor=edge, linewidth=lw)
        elif kind == "square":
            patch = Rectangle((x - size, y - size), size * 2, size * 2, facecolor=face, edgecolor=edge, linewidth=lw)
        else:
            verts = [
                (x, y - size * 1.15),
                (x + size * 1.05, y + size),
                (x - size * 1.05, y + size),
            ]
            patch = Polygon(verts, closed=True, facecolor=face, edgecolor=edge, linewidth=lw)
        self.ax.add_patch(patch)

    def text(self, x: float, y: float, value: str, size: float = 8, color: str = "#222222", bold: bool = False, align: str = "left") -> None:
        self.ax.text(
            x,
            y,
            value,
            fontsize=size,
            color=color,
            fontfamily="DejaVu Sans",
            fontweight="bold" if bold else "normal",
            horizontalalignment=align,
            verticalalignment="baseline",
        )

    def rotated_text(self, x: float, y: float, value: str, size: float = 8, color: str = "#222222") -> None:
        self.ax.text(
            x,
            y,
            value,
            fontsize=size,
            color=color,
            fontfamily="DejaVu Sans",
            horizontalalignment="center",
            verticalalignment="baseline",
            rotation=90,
            rotation_mode="anchor",
        )

    def save(self, path: Path, is_png: bool) -> None:
        if is_png:
            self.fig.savefig(path, format="png", dpi=300, facecolor="#FFFFFF")
        else:
            self.fig.savefig(path, format="pdf", facecolor="#FFFFFF")


def render_pair(name: str, width: float, height: float, draw: Any, output_dir: Path | None = None) -> tuple[Path, Path]:
    target_dir = output_dir if output_dir is not None else FIGURES
    pdf_path = target_dir / f"{name}.pdf"
    png_path = target_dir / f"{name}.png"
    use_cairo = ctypes.util.find_library("cairo") is not None
    if use_cairo:
        for path, is_png in ((pdf_path, False), (png_path, True)):
            cairo, surface, canvas = open_canvas(path, width, height, is_png)
            draw(canvas)
            close_canvas(cairo, surface, canvas, path, is_png)
    else:
        for path, is_png in ((pdf_path, False), (png_path, True)):
            mpl_canvas = MatplotlibCanvas(width, height)
            draw(mpl_canvas)
            mpl_canvas.save(path, is_png)
    return pdf_path, png_path


def title_block(c: Canvas, title: str, subtitle: str, width: float) -> None:
    c.text(width / 2, 25, title, 15, bold=True, align="center")
    c.text(width / 2, 41, subtitle, 8, color="#444444", align="center")


def panel_axes(c: Canvas, x: float, y: float, w: float, h: float, title: str,
               x_values: list[float], x_labels: list[str], ymin: float, ymax: float,
               ylabel: str, xlabel: str, yticks: list[float],
               margins: tuple[float, float, float, float] = (43, 12, 29, 33),
               x_pad: float = 0.0) -> dict[str, Any]:
    left, right, top, bottom = margins
    px, py, pw, ph = x + left, y + top, w - left - right, h - top - bottom
    x_lo = min(x_values) - x_pad
    x_hi = max(x_values) + x_pad
    x_span = x_hi - x_lo if x_hi > x_lo else 1.0
    c.text(x + w / 2, y + 12, title, 9.5, bold=True, align="center")
    for tick in yticks:
        ty = py + ph * (ymax - tick) / (ymax - ymin)
        c.line(px, ty, px + pw, ty, "#7A7F85" if abs(tick) < 1e-12 else "#E2E5E9", 0.85 if abs(tick) < 1e-12 else 0.45)
        c.text(px - 5, ty + 2.5, f"{tick:g}", 6.5, color="#3E454D", align="right")
    for xv, label in zip(x_values, x_labels):
        tx = px + pw * (xv - x_lo) / x_span
        c.line(tx, py, tx, py + ph, "#F0F1F3", 0.35)
        c.text(tx, py + ph + 13, label, 6.3, color="#30343A", align="center")
    c.line(px, py, px, py + ph, "#333333", 0.8)
    c.line(px, py + ph, px + pw, py + ph, "#333333", 0.8)
    c.text(px + pw / 2, py + ph + 27, xlabel, 7, align="center")
    c.rotated_text(x + 9, py + ph / 2, ylabel, 7)
    return {"x": lambda value: px + pw * (value - x_lo) / x_span,
            "y": lambda value: py + ph * (ymax - value) / (ymax - ymin),
            "px": px, "py": py, "pw": pw, "ph": ph}


def plot_series(c: Canvas, axes: dict[str, Any], series: list[dict[str, Any]], x_offset: float = 0,
                connect: bool = True, error_bars: bool = True, open_marker: bool = False) -> None:
    for item in series:
        points = item["points"]
        color, marker = item["color"], item.get("marker", "circle")
        dash = item.get("dash", ())
        if connect and len(points) > 1:
            for p1, p2 in zip(points, points[1:]):
                c.line(axes["x"](p1["x"] + x_offset) if x_offset else axes["x"](p1["x"]), axes["y"](p1["estimate"]),
                       axes["x"](p2["x"] + x_offset) if x_offset else axes["x"](p2["x"]), axes["y"](p2["estimate"]), color, 1.15, dash)
        for point in points:
            xv = point["x"] + x_offset
            xp, yp = axes["x"](xv), axes["y"](point["estimate"])
            if error_bars and "low" in point and "high" in point:
                low, high = axes["y"](point["low"]), axes["y"](point["high"])
                c.line(xp, high, xp, low, color, 0.75)
                c.line(xp - 2, high, xp + 2, high, color, 0.75)
                c.line(xp - 2, low, xp + 2, low, color, 0.75)
            c.marker(marker, xp, yp, color, 2.2, point.get("open", open_marker))


def legend(c: Canvas, items: list[dict[str, Any]], x: float, y: float, width: float, columns: int = 3, font: float = 7) -> None:
    cell = width / columns
    for i, item in enumerate(items):
        col, row = i % columns, i // columns
        xx, yy = x + col * cell, y + row * 14
        c.line(xx, yy - 2, xx + 17, yy - 2, item["color"], 1.3, item.get("dash", ()))
        c.marker(item.get("marker", "circle"), xx + 8.5, yy - 2, item["color"], 2.1, item.get("open", False))
        c.text(xx + 22, yy + 1, item["label"], font)


def round_extent(values: list[float], minimum: float = 2.0) -> tuple[float, float, float]:
    largest = max([abs(v) for v in values] + [minimum])
    step = 5 if largest > 10 else 2 if largest > 4 else 1
    bound = math.ceil(largest / step) * step
    if bound == 0:
        bound = step
    ticks = list(range(-bound, bound + 1, step))
    return -float(bound), float(bound), ticks


def condition_x(row: dict[str, str]) -> float:
    return 0.0 if row["corruption"] == "clean" else float(row["severity"])


def series_model_resolution(rows: list[dict[str, str]], model: str, resolution: int, *, reverse: bool = False, scale: float = 1.0) -> list[dict[str, float]]:
    result = []
    for row in sorted((r for r in rows if r["model"] == model and int(r["resolution"]) == resolution), key=lambda r: int(r["severity"])):
        sign = -1 if reverse else 1
        low, high = float(row["ci95_lower"]), float(row["ci95_upper"])
        if reverse:
            low, high = -high, -low
        result.append({"x": float(row["severity"]), "estimate": sign * float(row["difference_a_minus_b"]) * scale, "low": low * scale, "high": high * scale})
    return result


def make_fig1(clean_rows: list[dict[str, str]], output_dir: Path | None = None) -> Any:
    width, height = 960.0, 700.0
    all_values = []
    for r in clean_rows:
        all_values.extend([float(r["difference_a_minus_b"]) * -100, float(r["ci95_lower"]) * -100, float(r["ci95_upper"]) * -100])
    step = 5
    ymin = math.floor(min(all_values) / step) * step - step
    ymax = math.ceil(max(all_values) / step) * step + step
    ticks = [float(value) for value in range(int(ymin), int(ymax) + 1, step)]
    def draw(c: Canvas) -> None:
        title_block(c, "Corruption-related change in balanced accuracy", "Paired corrupted-minus-clean differences; 95% stratified bootstrap confidence intervals", width)
        for i, corruption in enumerate(CORRUPTIONS):
            col, row = i % 2, i // 2
            x, y, w, h = 38 + col * 458, 51 + row * 286, 442, 272
            axes = panel_axes(c, x, y, w, h, CORRUPTION_LABELS[corruption], [1,2,3,4,5], ["S1","S2","S3","S4","S5"], ymin, ymax,
                              "Change from clean (percentage points)", "Corruption severity", ticks)
            sr = [r for r in clean_rows if r["corruption"] == corruption and r["metric"] == "balanced_accuracy"]
            series = []
            for model in MODELS:
                for resolution in RESOLUTIONS:
                    pts = series_model_resolution(sr, model, resolution, reverse=True, scale=100)
                    series.append({"label": f"{MODEL_LABELS[model]}, {resolution}×{resolution}", "color": MODEL_COLORS[model],
                                   "marker": RES_MARKERS[resolution], "dash": RES_DASHES[resolution], "points": pts})
            offsets = [-0.16, -0.105, -0.05, 0.05, 0.105, 0.16]
            for line, offset in zip(series, offsets):
                plot_series(c, axes, [line], x_offset=offset)
        legend(c, [s for model in MODELS for s in [{"label": f"{MODEL_LABELS[model]}, {res}×{res}", "color": MODEL_COLORS[model], "marker": RES_MARKERS[res], "dash": RES_DASHES[res]} for res in RESOLUTIONS]], 75, 638, 810, columns=3)
        c.text(width / 2, 681, "Negative values indicate lower balanced accuracy under corruption than under the matched clean condition.", 7, color="#444444", align="center")
    return render_pair("fig01_clean_vs_corrupted_balanced_accuracy", width, height, draw, output_dir)


def make_fig2(resolution_rows: list[dict[str, str]], output_dir: Path | None = None) -> Any:
    width, height = 960.0, 700.0
    vals = [float(r[k]) * 100 for r in resolution_rows if r["metric"] == "balanced_accuracy" for k in ("difference_a_minus_b", "ci95_lower", "ci95_upper")]
    ymin, ymax, ticks = round_extent(vals, 2)
    pairs = [(28,64),(28,128),(64,128)]
    def draw(c: Canvas) -> None:
        title_block(c, "Paired balanced-accuracy differences across resolutions", "Resolution A minus resolution B; 95% paired bootstrap confidence intervals", width)
        for i, corruption in enumerate(CORRUPTIONS):
            col, row = i % 2, i // 2
            axes = panel_axes(c, 38 + col*458, 51 + row*286, 442, 272, CORRUPTION_LABELS[corruption],
                              [0,1,2,3,4,5], ["Clean","S1","S2","S3","S4","S5"], ymin, ymax,
                              "Resolution difference (percentage points)", "Condition", ticks, x_pad=0.22)
            sr = [r for r in resolution_rows if r["corruption"] in (corruption, "clean") and r["metric"] == "balanced_accuracy"]
            lines = []
            for model in MODELS:
                for ra, rb in pairs:
                    pts = []
                    for rowdata in sorted((r for r in sr if r["model"] == model and int(r["resolution_a"]) == ra and int(r["resolution_b"]) == rb), key=lambda r: int(r["severity"])):
                        xx = condition_x(rowdata)
                        pts.append({"x": xx, "estimate": float(rowdata["difference_a_minus_b"])*100,
                                    "low": float(rowdata["ci95_lower"])*100, "high": float(rowdata["ci95_upper"])*100})
                    lines.append({"label": f"{MODEL_LABELS[model]} {ra}-{rb}", "color": MODEL_COLORS[model],
                                  "marker": {"28-64":"circle","28-128":"square","64-128":"triangle"}[f"{ra}-{rb}"],
                                  "dash": RES_DASHES[ra], "points": pts})
            for line in lines:
                plot_series(c, axes, [line], x_offset=(-0.12 if line["marker"] == "circle" else 0.0 if line["marker"] == "square" else 0.12))
        items = []
        for model in MODELS:
            for ra, rb, marker in ((28,64,"circle"),(28,128,"square"),(64,128,"triangle")):
                items.append({"label": f"{MODEL_LABELS[model]}, {ra} vs {rb}", "color": MODEL_COLORS[model], "marker": marker, "dash": RES_DASHES[ra]})
        legend(c, items, 80, 638, 800, columns=3)
        c.text(width/2, 681, "The zero line marks equal performance; positive values favor the first-listed resolution.", 7, color="#444444", align="center")
    return render_pair("fig02_resolution_comparisons", width, height, draw, output_dir)


def make_fig3(architecture_rows: list[dict[str, str]], output_dir: Path | None = None) -> Any:
    width, height = 960.0, 700.0
    vals = [float(r[k]) * 100 for r in architecture_rows if r["metric"] == "balanced_accuracy" for k in ("difference_a_minus_b", "ci95_lower", "ci95_upper")]
    ymin, ymax, ticks = round_extent(vals, 2)
    def draw(c: Canvas) -> None:
        title_block(c, "Custom CNN versus MobileNet balanced accuracy", "Custom CNN minus MobileNetV3-Small; 95% paired bootstrap confidence intervals", width)
        for i, corruption in enumerate(CORRUPTIONS):
            col, row = i % 2, i // 2
            axes = panel_axes(c, 38+col*458, 51+row*286, 442, 272, CORRUPTION_LABELS[corruption], [0,1,2,3,4,5], ["Clean","S1","S2","S3","S4","S5"],
                              ymin,ymax,"Custom CNN - MobileNet (percentage points)","Condition",ticks, x_pad=0.22)
            sr = [r for r in architecture_rows if r["corruption"] in (corruption, "clean") and r["metric"] == "balanced_accuracy"]
            for resolution in RESOLUTIONS:
                pts = []
                for r in sorted((r for r in sr if int(r["resolution"]) == resolution), key=lambda r: int(r["severity"])):
                    pts.append({"x":condition_x(r),"estimate":float(r["difference_a_minus_b"])*100,
                                "low":float(r["ci95_lower"])*100,"high":float(r["ci95_upper"])*100})
                plot_series(c, axes, [{"points":pts,"color":RES_COLORS[resolution],"marker":RES_MARKERS[resolution],"dash":RES_DASHES[resolution]}], x_offset=(resolution-64)/350)
        legend(c,[{"label":f"{r}×{r}","color":RES_COLORS[r],"marker":RES_MARKERS[r],"dash":RES_DASHES[r]} for r in RESOLUTIONS],250,638,460,columns=3)
        c.text(width/2,681,"Positive values favor Custom CNN; negative values favor MobileNetV3-Small.",7,color="#444444",align="center")
    return render_pair("fig03_custom_cnn_vs_mobilenet",width,height,draw,output_dir)


def make_fig4(type_rows: list[dict[str, str]], output_dir: Path | None = None) -> Any:
    width,height=1080.0,760.0
    vals=[float(r[k])*100 for r in type_rows if r["metric"]=="balanced_accuracy" for k in ("difference_a_minus_b","ci95_lower","ci95_upper")]
    ymin,ymax,ticks=round_extent(vals,2)
    pair_order=[]
    for row in type_rows:
        if row["metric"]=="balanced_accuracy":
            pair=(row["corruption_a"],row["corruption_b"])
            if pair not in pair_order: pair_order.append(pair)
    def draw(c:Canvas)->None:
        title_block(c,"Paired balanced-accuracy differences between corruption types","Corruption A minus corruption B at matched severity; 95% paired bootstrap confidence intervals",width)
        for i,model in enumerate(MODELS):
            for j,resolution in enumerate(RESOLUTIONS):
                idx=i*3+j; col=idx%3; row=idx//3
                axes=panel_axes(c,35+col*350,55+row*330,335,315,f"{MODEL_LABELS[model]}, {resolution}×{resolution}",
                                [1,2,3,4,5],["S1","S2","S3","S4","S5"],ymin,ymax,
                                "Difference (percentage points)","Matched severity",ticks,margins=(42,10,29,33))
                sr=[r for r in type_rows if r["model"]==model and int(r["resolution"])==resolution and r["metric"]=="balanced_accuracy"]
                lines=[]
                for pi,pair in enumerate(pair_order):
                    pts=[]
                    for r in sorted((r for r in sr if (r["corruption_a"],r["corruption_b"])==pair),key=lambda r:int(r["severity"])):
                        pts.append({"x":float(r["severity"]),"estimate":float(r["difference_a_minus_b"])*100,
                                    "low":float(r["ci95_lower"])*100,"high":float(r["ci95_upper"])*100})
                    label=f"{CORRUPTION_LABELS[pair[0]]} - {CORRUPTION_LABELS[pair[1]]}"
                    lines.append({"label":label,"points":pts,"color":PAIR_COLORS[pi],"marker":"circle","dash":()})
                offsets=[(j-2.5)*0.035 for j in range(6)]
                for line,offset in zip(lines,offsets): plot_series(c,axes,[line],x_offset=offset)
        legend(c,[{"label":f"{CORRUPTION_LABELS[a]} - {CORRUPTION_LABELS[b]}","color":PAIR_COLORS[i],"marker":"circle"} for i,(a,b) in enumerate(pair_order)],55,723,970,columns=3,font=6.7)
        c.text(width/2,754,"Positive values favor corruption A; the same image indices are paired in each comparison.",6.7,color="#444444",align="center")
    return render_pair("fig04_corruption_type_comparisons",width,height,draw,output_dir)


def make_fig5(point_rows:list[dict[str,str]],severity_rows:list[dict[str,str]],output_dir:Path|None=None)->Any:
    width,height=1020.0,760.0
    def draw(c:Canvas)->None:
        title_block(c,"Balanced accuracy across corruption severity","Upper: observed condition scores (descriptive); lower: paired adjacent-severity change with 95% confidence intervals",width)
        for i,corruption in enumerate(CORRUPTIONS):
            col,row=i%2,i//2; x,y,w,h=42+col*482,53+row*313,464,300
            c.text(x+w/2,y+10,CORRUPTION_LABELS[corruption],9.5,bold=True,align="center")
            top={"x":lambda v:x+52+(w-69)*(v-1)/4,"y":lambda v:y+28+(122)*(0.95-v)/(0.95-0.45)}
            # upper condition curves are observed scores, so no pointwise CIs are drawn.
            for val in (0.5,0.6,0.7,0.8,0.9):
                yy=top["y"](val); c.line(x+52,yy,x+w-17,yy,"#E2E5E9",0.45); c.text(x+46,yy+2.5,f"{val*100:.0f}",6.2,align="right")
            for sev in range(1,6):
                xx=top["x"](sev); c.line(xx,y+28,xx,y+150,"#F0F1F3",0.35); c.text(xx,y+161,f"S{sev}",6.1,align="center")
            c.line(x+52,y+28,x+52,y+150,"#333333",0.8); c.line(x+52,y+150,x+w-17,y+150,"#333333",0.8)
            c.rotated_text(x+12,y+90,"Balanced accuracy (%)",6.3)
            points=[r for r in point_rows if r["corruption"]==corruption]
            for model in MODELS:
                for resolution in RESOLUTIONS:
                    selected=sorted((r for r in points if r["model"]==model and int(r["resolution"])==resolution),key=lambda r:int(r["severity"]))
                    color=MODEL_COLORS[model]; dash=RES_DASHES[resolution]
                    coords=[(top["x"](int(r["severity"])),top["y"](float(r["balanced_accuracy"]))) for r in selected]
                    for a,b in zip(coords,coords[1:]): c.line(a[0],a[1],b[0],b[1],color,1.1,dash)
                    for xx,yy in coords: c.marker(RES_MARKERS[resolution],xx,yy,color,2.1)
            c.text(x+w/2,y+180,"Paired balanced-accuracy change as severity increases",7,bold=True,align="center")
            sr=[r for r in severity_rows if r["corruption"]==corruption and r["metric"]=="balanced_accuracy"]
            bound=max([2.0]+[abs(float(r[k])*100) for r in sr for k in ("difference_a_minus_b","ci95_lower","ci95_upper")])
            bound=max(2.0,math.ceil(bound/5)*5)
            bottom={"x":lambda v:x+65+(w-82)*(v-1.5)/3,"y":lambda v:y+203+61*(bound-v)/(2*bound)}
            for val in (-bound,0,bound):
                yy=bottom["y"](val); c.line(x+65,yy,x+w-17,yy,"#E2E5E9" if val else "#777777",0.45 if val else 0.8)
                c.text(x+59,yy+2.3,f"{val:g}",6.0,align="right")
            for transition in range(1,5):
                xx=bottom["x"](transition+0.5); c.line(xx,y+203,xx,y+264,"#F0F1F3",0.35); c.text(xx,y+275,f"{transition}→{transition+1}",5.8,align="center")
            c.line(x+65,y+203,x+65,y+264,"#333333",0.7); c.line(x+65,y+264,x+w-17,y+264,"#333333",0.7)
            c.rotated_text(x+17,y+233,"Higher minus lower (pp)",5.7)
            sr=[r for r in severity_rows if r["corruption"]==corruption and r["metric"]=="balanced_accuracy"]
            offsets=[(j-2.5)*0.022 for j in range(6)]
            combos=[(m,r) for m in MODELS for r in RESOLUTIONS]
            for offset,(model,resolution) in zip(offsets,combos):
                rows=sorted((r for r in sr if r["model"]==model and int(r["resolution"])==resolution),key=lambda r:int(r["severity_a"]))
                color=MODEL_COLORS[model]
                for r in rows:
                    xx=bottom["x"](int(r["severity_a"])+0.5+offset)
                    est=-float(r["difference_a_minus_b"])*100; low=-float(r["ci95_upper"])*100; high=-float(r["ci95_lower"])*100
                    yy=bottom["y"](est); lo=bottom["y"](low); hi=bottom["y"](high)
                    c.line(xx,hi,xx,lo,color,0.65); c.line(xx-1.8,hi,xx+1.8,hi,color,0.65); c.line(xx-1.8,lo,xx+1.8,lo,color,0.65)
                    c.marker(RES_MARKERS[resolution],xx,yy,color,1.8)
        legend(c,[{"label":f"{MODEL_LABELS[m]}, {r}×{r}","color":MODEL_COLORS[m],"marker":RES_MARKERS[r],"dash":RES_DASHES[r]} for m in MODELS for r in RESOLUTIONS],90,702,840,columns=3,font=7)
        c.text(width/2,748,"Top curves show condition estimates without absolute-score CIs; bottom intervals are paired Stage 12 contrasts.",6.8,color="#444444",align="center")
    return render_pair("fig05_corruption_severity_curves",width,height,draw,output_dir)


def make_fig6(architecture_rows:list[dict[str,str]],output_dir:Path|None=None)->Any:
    width,height=960.0,700.0
    vals=[float(r[k])*100 for r in architecture_rows for k in ("difference_a_minus_b","ci95_lower","ci95_upper")]
    ymin,ymax,ticks=round_extent(vals,2)
    def draw(c:Canvas)->None:
        title_block(c,"Architecture differences in accuracy and balanced accuracy","Custom CNN minus MobileNetV3-Small; paired 95% bootstrap confidence intervals",width)
        for i,corruption in enumerate(CORRUPTIONS):
            col,row=i%2,i//2
            axes=panel_axes(c,38+col*458,51+row*286,442,272,CORRUPTION_LABELS[corruption],[0,1,2,3,4,5],["Clean","S1","S2","S3","S4","S5"],
                            ymin,ymax,"Architecture difference (percentage points)","Condition",ticks,x_pad=0.22)
            sr=[r for r in architecture_rows if r["corruption"] in (corruption,"clean")]
            for metric in ("balanced_accuracy","accuracy"):
                for resolution in RESOLUTIONS:
                    pts=[]
                    for r in sorted((r for r in sr if r["metric"]==metric and int(r["resolution"])==resolution),key=lambda r:int(r["severity"])):
                        pts.append({"x":condition_x(r),"estimate":float(r["difference_a_minus_b"])*100,
                                    "low":float(r["ci95_lower"])*100,"high":float(r["ci95_upper"])*100})
                    plot_series(c,axes,[{"points":pts,"color":RES_COLORS[resolution],"marker":RES_MARKERS[resolution],
                                         "dash":() if metric=="balanced_accuracy" else (3.2,2.1),"open":metric=="accuracy"}],
                                x_offset=((resolution-64)/420)+(0 if metric=="balanced_accuracy" else 0.045))
        legend(c,[{"label":f"{r}×{r}, balanced accuracy","color":RES_COLORS[r],"marker":RES_MARKERS[r]} for r in RESOLUTIONS]+
                 [{"label":f"{r}×{r}, accuracy","color":RES_COLORS[r],"marker":RES_MARKERS[r],"dash":(3.2,2.1),"open":True} for r in RESOLUTIONS],55,638,850,columns=3,font=6.8)
        c.text(width/2,681,"Balanced accuracy is primary (solid, filled markers); accuracy is secondary (dashed, open markers).",7,color="#444444",align="center")
    return render_pair("fig06_accuracy_and_balanced_accuracy",width,height,draw,output_dir)


def validate_inputs() -> dict[str, Any]:
    metadata=json.loads((STAGE12/"validation_summary.json").read_text(encoding="utf-8"))
    if metadata.get("status")!="complete" or metadata.get("bootstrap_replicates")!=10000 or metadata.get("bootstrap_seed")!=20261230:
        raise ValueError("Stage 12 validation metadata is incomplete or unexpected.")
    points=read_csv(STAGE12/"tables/condition_point_estimates.csv")
    expected={(m,r,"clean",0) for m in MODELS for r in RESOLUTIONS}
    expected|={(m,r,c,s) for m in MODELS for r in RESOLUTIONS for c in CORRUPTIONS for s in range(1,6)}
    point_map={(r["model"],int(r["resolution"]),r["corruption"],int(r["severity"])):r for r in points}
    if len(points)!=126 or set(point_map)!=expected: raise ValueError("Stage 12 point estimates have incomplete/duplicate condition coverage.")
    agg=read_csv(STAGE10/"aggregate_metrics.csv")
    agg_map={(r["model"],int(r["resolution"]),r["corruption"],int(r["severity"])):r for r in agg}
    if set(agg_map)!=expected: raise ValueError("Stage 10 aggregate keys do not match Stage 12 conditions.")
    for key in expected:
        for metric in ("balanced_accuracy","accuracy"):
            if abs(float(point_map[key][metric])-float(agg_map[key][metric]))>1e-12:
                raise ValueError(f"Stage 12 point estimate and Stage 10 aggregate disagree: {key} {metric}")
    files={
        "clean_vs_corrupted.csv":120,"resolution_contrasts.csv":126,"architecture_contrasts.csv":63,
        "corruption_type_contrasts.csv":180,"severity_contrasts.csv":96,
    }
    tables={name:read_csv(STAGE12/"tables"/name) for name in files}
    for name,n in files.items():
        if len(tables[name])!=n*2: raise ValueError(f"Unexpected Stage 12 row count in {name}: {len(tables[name])}")
        for row in tables[name]:
            if row["metric"] not in ("balanced_accuracy","accuracy") or row["resampling"]!="paired_stratified_test_image_indices":
                raise ValueError(f"Unexpected metric or resampling label in {name}")
            for field in ("difference_a_minus_b","ci95_lower","ci95_upper"):
                if not math.isfinite(float(row[field])): raise ValueError(f"Non-finite Stage 12 interval in {name}")
            if float(row["ci95_lower"])>float(row["ci95_upper"]): raise ValueError(f"Reversed CI in {name}")
    if not (STAGE10/"predictions.csv").is_file(): raise FileNotFoundError(STAGE10/"predictions.csv")
    return {"point_estimate_conditions":len(points),"stage10_aggregate_conditions":len(agg),
            "contrast_rows":{name:len(rows) for name,rows in tables.items()},
            "known_auc_discrepancy_recorded":bool(metadata.get("known_roc_auc_discrepancy")),
            "paired_ci_seed":metadata["bootstrap_seed"],"paired_ci_replicates":metadata["bootstrap_replicates"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=FIGURES)
    args = parser.parse_args()
    output_dir: Path = args.output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite Stage 13 figures: {output_dir}")
    validation = validate_inputs()
    output_dir.mkdir(parents=True)
    outputs = []
    outputs += make_fig1(read_csv(STAGE12 / "tables/clean_vs_corrupted.csv"), output_dir)
    outputs += make_fig2(read_csv(STAGE12 / "tables/resolution_contrasts.csv"), output_dir)
    outputs += make_fig3(read_csv(STAGE12 / "tables/architecture_contrasts.csv"), output_dir)
    outputs += make_fig4(read_csv(STAGE12 / "tables/corruption_type_contrasts.csv"), output_dir)
    outputs += make_fig5(read_csv(STAGE12 / "tables/condition_point_estimates.csv"), read_csv(STAGE12 / "tables/severity_contrasts.csv"), output_dir)
    outputs += make_fig6(read_csv(STAGE12 / "tables/architecture_contrasts.csv"), output_dir)
    for path in outputs:
        if not path.is_file() or path.stat().st_size < 5000:
            raise ValueError(f"Missing or unexpectedly small figure: {path}")
    validation["figure_files"] = [path.name for path in outputs]
    validation["figure_count"] = len(outputs) // 2
    validation["formats"] = ["PNG, 300 dpi", "PDF, vector"]
    validation["renderer"] = "cairo" if ctypes.util.find_library("cairo") is not None else "matplotlib"
    summary_path = STAGE13 / "validation_summary.json" if output_dir == FIGURES.resolve() else output_dir / "validation_summary.json"
    summary_path.write_text(json.dumps(validation, indent=2) + "\n", encoding="utf-8")
    print(f"Validated Stage 10/12 inputs; exported {validation['figure_count']} figures as PNG and PDF using {validation['renderer']}.")
    print(f"Figure directory: {output_dir}")


if __name__=="__main__":
    main()
