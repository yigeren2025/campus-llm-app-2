"""Dependency-free SVG plotting helpers for experiment reports.

The project only requires numpy/fastapi/uvicorn.  To keep the reproduction
command free of matplotlib, the experiment script writes small SVG files
directly.  Charts are intentionally simple: line charts and heatmaps.
"""
from pathlib import Path
from xml.sax.saxutils import escape
import math

FONT = "'Microsoft YaHei','PingFang SC','SimHei',Arial,sans-serif"
COLORS = ("#2563eb", "#dc2626", "#16a34a", "#9333ea",
          "#f59e0b", "#0891b2", "#4b5563")


def _fmt(value, digits=None):
    if digits is not None:
        if isinstance(digits, str):
            return format(float(value), digits)
        return f"{float(value):.{digits}f}"
    value = float(value)
    if abs(value) >= 100:
        return f"{value:.0f}"
    if abs(value) >= 10:
        return f"{value:.1f}"
    if abs(value) >= 1:
        return f"{value:.2f}"
    if abs(value) >= 0.01:
        return f"{value:.3f}"
    return f"{value:.4f}"


def _nice_ticks(vmin, vmax, n=5):
    if not math.isfinite(vmin) or not math.isfinite(vmax):
        return [0.0, 1.0]
    if vmax <= vmin:
        pad = abs(vmin) * 0.05 or 1.0
        vmin, vmax = vmin - pad, vmax + pad
    span = vmax - vmin
    raw = span / max(n, 1)
    exponent = math.floor(math.log10(raw)) if raw > 0 else 0
    magnitude = 10 ** exponent
    norm = raw / magnitude
    if norm <= 1:
        step = 1.0
    elif norm <= 2:
        step = 2.0
    elif norm <= 5:
        step = 5.0
    else:
        step = 10.0
    step *= magnitude
    start = math.floor(vmin / step) * step
    end = math.ceil(vmax / step) * step
    ticks = []
    value = start
    while value <= end + step * 1e-9:
        ticks.append(round(value, 10))
        value += step
    return ticks


def line_chart(path, series, title, xlabel, ylabel, width=780, height=440,
               xticks=None, yticks=None, x_min=None, x_max=None,
               y_min=None, y_max=None, y_format=None, show_points=None):
    """Write a multi-series line chart as SVG.

    series: [{"name": str, "x": [...], "y": [...]}, ...]
    """
    if not series:
        raise ValueError("series must not be empty")
    xs = [float(v) for s in series for v in s["x"]]
    ys = [float(v) for s in series for v in s["y"]]
    xmin = min(xs) if x_min is None else x_min
    xmax = max(xs) if x_max is None else x_max
    ymin = min(ys) if y_min is None else y_min
    ymax = max(ys) if y_max is None else y_max
    if xmax == xmin:
        xmax += 1
    if ymax == ymin:
        ymax += 1
    x_ticks = xticks if xticks is not None else _nice_ticks(xmin, xmax, 6)
    y_ticks = yticks if yticks is not None else _nice_ticks(ymin, ymax, 5)
    # Do not draw grid labels outside the data range.  This keeps the axis
    # honest and prevents labels from being clipped above the plot area.
    x_ticks = [t for t in x_ticks if xmin - 1e-9 <= t <= xmax + 1e-9]
    y_ticks = [t for t in y_ticks if ymin - 1e-9 <= t <= ymax + 1e-9]
    left, right, top, bottom = 78, 30, 72, 60
    plot_w = width - left - right
    plot_h = height - top - bottom

    def sx(x):
        return left + (float(x) - xmin) / (xmax - xmin) * plot_w

    def sy(y):
        return top + (ymax - float(y)) / (ymax - ymin) * plot_h

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{width/2:.1f}" y="28" text-anchor="middle" font-family="{FONT}" '
        f'font-size="17" font-weight="600" fill="#111827">{escape(title)}</text>',
        f'<text x="{left + plot_w/2:.1f}" y="{height-18}" text-anchor="middle" '
        f'font-family="{FONT}" font-size="13" fill="#374151">{escape(xlabel)}</text>',
        f'<text x="18" y="{top + plot_h/2:.1f}" text-anchor="middle" '
        f'font-family="{FONT}" font-size="13" fill="#374151" '
        f'transform="rotate(-90 18 {top + plot_h/2:.1f})">{escape(ylabel)}</text>',
    ]

    for tick in y_ticks:
        y = sy(tick)
        lines.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_w}" y2="{y:.2f}" '
            f'stroke="#e5e7eb" stroke-width="1"/>')
        lines.append(
            f'<text x="{left - 10}" y="{y + 4:.2f}" text-anchor="end" '
            f'font-family="{FONT}" font-size="12" fill="#4b5563">'
            f'{escape(_fmt(tick, y_format))}</text>')
    for tick in x_ticks:
        x = sx(tick)
        lines.append(
            f'<line x1="{x:.2f}" y1="{top + plot_h}" x2="{x:.2f}" '
            f'y2="{top + plot_h + 5}" stroke="#6b7280" stroke-width="1"/>')
        label = _fmt(tick) if isinstance(tick, float) and not float(tick).is_integer() else str(int(tick))
        lines.append(
            f'<text x="{x:.2f}" y="{top + plot_h + 21}" text-anchor="middle" '
            f'font-family="{FONT}" font-size="12" fill="#4b5563">{escape(label)}</text>')

    lines.append(
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" '
        f'y2="{top + plot_h}" stroke="#374151" stroke-width="1.2"/>')
    lines.append(
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" '
        f'stroke="#374151" stroke-width="1.2"/>')

    # Legend, wrapped to at most 3 items per line.
    legend_x = left
    legend_y = 48
    for index, item in enumerate(series):
        color = item.get("color", COLORS[index % len(COLORS)])
        offset = 190 * (index % 3)
        row = index // 3
        lx = legend_x + offset
        ly = legend_y + row * 20
        lines.append(
            f'<line x1="{lx}" y1="{ly}" x2="{lx + 24}" y2="{ly}" '
            f'stroke="{color}" stroke-width="3"/>')
        lines.append(
            f'<text x="{lx + 31}" y="{ly + 4}" font-family="{FONT}" '
            f'font-size="12" fill="#374151">{escape(str(item["name"]))}</text>')

    for index, item in enumerate(series):
        color = item.get("color", COLORS[index % len(COLORS)])
        pairs = sorted(zip(item["x"], item["y"]), key=lambda pair: pair[0])
        points = " ".join(
            f"{sx(x):.2f},{sy(y):.2f}" for x, y in pairs)
        lines.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2.2" '
            f'stroke-linejoin="round" stroke-linecap="round" points="{points}"/>')
        do_points = show_points if show_points is not None else len(pairs) <= 20
        if do_points:
            for x, y in pairs:
                lines.append(
                    f'<circle cx="{sx(x):.2f}" cy="{sy(y):.2f}" r="3" '
                    f'fill="#ffffff" stroke="{color}" stroke-width="1.6"/>')

    lines.append("</svg>")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def heatmap(path, row_labels, col_labels, values, title, xlabel, ylabel,
            width=780, height=480, value_format=".3f"):
    """Write a labelled SVG heatmap."""
    nrows, ncols = len(row_labels), len(col_labels)
    flat = [float(v) for row in values for v in row]
    vmin, vmax = min(flat), max(flat)
    if vmax == vmin:
        vmax += 1e-9
    left, right, top, bottom = 86, 26, 82, 64
    plot_w = width - left - right
    plot_h = height - top - bottom
    cw, ch = plot_w / ncols, plot_h / nrows
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{width/2:.1f}" y="30" text-anchor="middle" font-family="{FONT}" '
        f'font-size="17" font-weight="600" fill="#111827">{escape(title)}</text>',
        f'<text x="{left + plot_w/2:.1f}" y="{height-18}" text-anchor="middle" '
        f'font-family="{FONT}" font-size="13" fill="#374151">{escape(xlabel)}</text>',
        f'<text x="20" y="{top + plot_h/2:.1f}" text-anchor="middle" '
        f'font-family="{FONT}" font-size="13" fill="#374151" '
        f'transform="rotate(-90 20 {top + plot_h/2:.1f})">{escape(ylabel)}</text>',
    ]
    for i, label in enumerate(row_labels):
        y = top + (i + 0.5) * ch
        lines.append(
            f'<text x="{left - 12}" y="{y + 4:.2f}" text-anchor="end" '
            f'font-family="{FONT}" font-size="12" fill="#374151">{escape(str(label))}</text>')
    for i in range(nrows):
        for j in range(ncols):
            value = float(values[i][j])
            ratio = (value - vmin) / (vmax - vmin)
            # light (#f8fafc) to dark blue (#1e3a8a)
            r = int(248 + (30 - 248) * ratio)
            g = int(250 + (58 - 250) * ratio)
            b = int(252 + (138 - 252) * ratio)
            fill = f"#{r:02x}{g:02x}{b:02x}"
            text_color = "#ffffff" if ratio > 0.55 else "#111827"
            x, y = left + j * cw, top + i * ch
            lines.append(
                f'<rect x="{x:.2f}" y="{y:.2f}" width="{cw:.2f}" height="{ch:.2f}" '
                f'fill="{fill}" stroke="#ffffff" stroke-width="1.5"/>')
            lines.append(
                f'<text x="{x + cw/2:.2f}" y="{y + ch/2 + 4:.2f}" '
                f'text-anchor="middle" font-family="{FONT}" font-size="12" '
                f'fill="{text_color}">{escape(format(value, value_format))}</text>')
    for j, label in enumerate(col_labels):
        x = left + (j + 0.5) * cw
        lines.append(
            f'<text x="{x:.2f}" y="{top + plot_h + 20}" text-anchor="middle" '
            f'font-family="{FONT}" font-size="12" fill="#374151">{escape(str(label))}</text>')
    lines.append("</svg>")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines), encoding="utf-8")
