"""Charts (plain SVG, 760 units wide) and the page frame that all sprint reports share."""

import html
import re
from pathlib import Path
from statistics import mean

SRC = Path(__file__).parent / "src"
FRAME = {
    "en": {"other_name": "Русский", "theme_label": "Theme", "theme_system": "System", "theme_light": "Light", "theme_dark": "Dark"},
    "ru": {"other_name": "English", "theme_label": "Тема", "theme_system": "Системная", "theme_light": "Светлая", "theme_dark": "Тёмная"},
}


def esc(x) -> str:
    return html.escape(str(x), quote=True)


def axes(w, h, left, top, y_max, ticks, y_label, fmt=str) -> str:
    out = [f'<text x="{left}" y="{top - 14}">{esc(y_label)}</text>']
    for t in ticks:
        y = top + h - h * t / y_max
        out.append(f'<line class="grid" x1="{left}" x2="{left + w}" y1="{y:.1f}" y2="{y:.1f}"/>'
                   f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end">{fmt(t)}</text>')
    return "".join(out)


def bars(groups, series, values, y_max, ticks, y_label, width=760, floor=None, fmt="{:.2f}", x_label="") -> str:
    """values[series][group] = (mean, low, high) or (mean,)."""
    left, top, h, w = 44, 34, 210, width - 54
    slot = w / len(groups)
    bw = 24
    out = [axes(w, h, left, top, y_max, ticks, y_label)]
    for gi, g in enumerate(groups):
        x0 = left + slot * (gi + 0.5) - (len(series) * (bw + 26) - 26) / 2
        for si, s in enumerate(series):
            v = values[s][g]
            x, bh = x0 + si * (bw + 26), h * v[0] / y_max
            y = top + h - bh
            tip = f"{s}, {g}: {fmt.format(v[0])}" + (f" (95 % CI {fmt.format(v[1])}–{fmt.format(v[2])})" if len(v) > 1 else "")
            out.append(f'<path class="f{si + 1}" data-tip="{esc(tip)}" d="M{x:.1f},{top + h}V{y + 4:.1f}q0,-4 4,-4h{bw - 8}q4,0 4,4V{top + h}z"/>')
            label_y = y
            if len(v) > 1:
                lo, hi = top + h - h * v[1] / y_max, top + h - h * v[2] / y_max
                out.append(f'<line class="ci" x1="{x + bw / 2:.1f}" x2="{x + bw / 2:.1f}" y1="{lo:.1f}" y2="{hi:.1f}"/>')
                label_y = hi
            out.append(f'<text class="v" x="{x + bw / 2:.1f}" y="{label_y - 6:.1f}" text-anchor="middle">{fmt.format(v[0])}</text>')
        out.append(f'<text x="{left + slot * (gi + 0.5):.1f}" y="{top + h + 20}" text-anchor="middle">{esc(g)}</text>')
    if floor:
        y = top + h - h * floor[1] / y_max
        out.append(f'<line x1="{left}" x2="{left + w}" y1="{y:.1f}" y2="{y:.1f}" stroke="var(--muted)" stroke-width="1.5" stroke-dasharray="6 4"/>')
    if x_label:
        out.append(f'<text x="{left + w / 2}" y="{top + h + 42}" text-anchor="middle">{esc(x_label)}</text>')
    return f'<svg viewBox="0 0 {width} {top + h + (50 if x_label else 30)}" role="img">{"".join(out)}</svg>'


def stacked(rows_, names, full: int = 0) -> str:
    """Horizontal bars, one for each row, split into counts. All have equal length, or `full` counts fill the width."""
    left, w, out = 250, 500, []
    for i, (label, counts) in enumerate(rows_):
        y, x, total = 6 + i * 44, left, sum(counts)
        out.append(f'<text x="{left - 12}" y="{y + 19}" text-anchor="end">{esc(label)}</text>')
        for k, c in enumerate(counts):
            width = w * c / (full or total)
            out.append(f'<rect class="g{k}" x="{x:.1f}" y="{y}" width="{max(width - 2, 0):.1f}" height="28" rx="4" '
                       f'data-tip="{esc(f"{label}: {names[k]}, {c} / {total}")}"/>'
                       f'<text class="g{k}t" x="{x + 10:.1f}" y="{y + 19}">{c}</text>')
            x += width
    return f'<svg viewBox="0 0 760 {len(rows_) * 44}" role="img">{"".join(out)}</svg>'


def scatter(series, x_max, x_ticks, y_max, y_ticks, x_label, y_label) -> str:
    left, top, h, w = 44, 34, 240, 685
    out = [axes(w, h, left, top, y_max, y_ticks, y_label)]
    out += [f'<text x="{left + w * t / x_max:.1f}" y="{top + h + 20}" text-anchor="middle">{t:,}</text>' for t in x_ticks]
    for si, (name, pts) in enumerate(series.items()):
        out += [f'<circle class="f{si + 1}" cx="{left + w * x / x_max:.1f}" cy="{top + h - h * y / y_max:.1f}" r="5" '
                f'data-tip="{esc(f"{name}: {x:,} tokens, {y:.1f} s")}"/>' for x, y in pts]
    out.append(f'<text x="{left + w / 2}" y="{top + h + 42}" text-anchor="middle">{esc(x_label)}</text>')
    return f'<svg viewBox="0 0 760 {top + h + 50}" role="img">{"".join(out)}</svg>'


def lines(xs, series, y_max, ticks, x_label, y_label, fmt="{:.0f} %") -> str:
    """One line for each series. The last value stands at the end of the line."""
    left, top, h, w = 44, 34, 240, 640
    px = lambda i: left + 20 + i * (w - 40) / (len(xs) - 1)
    out = [axes(w, h, left, top, y_max, ticks, y_label)]
    out += [f'<text x="{px(i):.1f}" y="{top + h + 20}" text-anchor="middle">{x}</text>' for i, x in enumerate(xs)]
    for si, (name, ys) in enumerate(series.items()):
        pts = [(px(i), top + h - h * y / y_max) for i, y in enumerate(ys)]
        out.append(f'<polyline fill="none" stroke="var(--s{si + 1})" stroke-width="2" '
                   f'points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in pts)}"/>')
        out += [f'<circle class="f{si + 1}" cx="{a:.1f}" cy="{b:.1f}" r="5" '
                f'data-tip="{esc(f"{name}, k = {x}: {fmt.format(y)}")}"/>' for (a, b), x, y in zip(pts, xs, ys)]
        out.append(f'<text class="v" x="{pts[-1][0] + 12:.1f}" y="{pts[-1][1] + 4:.1f}">{fmt.format(ys[-1])}</text>')
    out.append(f'<text x="{left + w / 2}" y="{top + h + 42}" text-anchor="middle">{esc(x_label)}</text>')
    return f'<svg viewBox="0 0 760 {top + h + 50}" role="img">{"".join(out)}</svg>'


def legend(names) -> str:
    return '<div class="legend">' + "".join(
        f'<span><i style="background:var(--s{i + 1})"></i>{esc(n)}</span>' for i, n in enumerate(names)) + "</div>"


def slope(pts) -> float:
    mx, my = mean(p[0] for p in pts), mean(p[1] for p in pts)
    return sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, y in pts)


def number_format(lang: str):
    """Return functions for a decimal number, a large whole number and a confidence interval."""
    num = lambda x, d=2: (f"{x:.{d}f}" if lang == "en" else f"{x:.{d}f}".replace(".", ",")).replace("-", "\u2212")
    big = lambda x: f"{x:,}" if lang == "en" else f"{x:,}".replace(",", " ")
    ci = lambda v, d=2: (f"{num(v[0], d)} ({num(v[1], d)} to {num(v[2], d)})" if lang == "en"
                         else f"{num(v[0], d)} (от {num(v[1], d)} до {num(v[2], d)})")
    return num, big, ci


def build_page(sprint: int | str, lang: str, values: dict) -> str:
    """Fill the page frame and the text of one sprint, or of the complete report ("report"), with the values."""
    name = sprint if isinstance(sprint, str) else f"sprint{sprint}"
    values = values | FRAME[lang] | {"lang": lang, "other_file": f"{name}_{'ru' if lang == 'en' else 'en'}.html"}
    page = (SRC / "page.html").read_text().replace("{{body}}", (SRC / f"{name}.{lang}.html").read_text())
    for part in ("summary", "results"):
        page = page.replace("{{%s}}" % part, (SRC / f"{name}.{part}.{lang}.html").read_text())
    page = re.sub(r"\{\{(\w[\w.]*)\}\}", lambda m: str(values[m[1]]), page)
    if lang == "ru":  # number format in the figures
        page = re.sub(r">(\d+),(\d{3})</text>", ">\\1\u00a0\\2</text>", page)
        page = re.sub(r">(\d+)\.(\d+)</text>", r">\1,\2</text>", page)
    # No line break inside a number. Change only visible text, not the attributes of the figures.
    head, main = page.split("<main>")
    main = re.sub(r">[^<]+<", lambda m: re.sub(r"(?<=\d) (?=%|\d{3}\b)", "\u00a0", m[0]), main)
    return head + "<main>" + main
