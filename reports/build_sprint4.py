"""Build the Sprint 4 reports (English and Russian) from the measured results.

Usage: uv run python reports/build_sprint4.py
"""

import base64
import json
from pathlib import Path
from statistics import mean, median

from common import axes, build_page, esc, legend, number_format
from support_assistant import monitor, service
from support_assistant.metrics import mean_ci, token_f1

HERE = Path(__file__).parent
RESULTS = HERE.parent / "results" / "sprint4"
LABELS = {
    "en": {"title": "Sprint 4: Production", "time": "Time, s", "phases": ["Model: select the tool", "Help search", "Model: write", "Self-check"],
           "threads": ["Time for the ticket, s", "Customers with an answer", "Customers refused at once", "Longest time for an answer, s"],
           "slots": {1: "1 slot", 2: "2 slots"}, "rate": "Customers per minute", "until": "Mean time until the answer, s",
           "tip": "{}, {} customers per minute: {} s", "load": {"normal": "Normal hour ({} per minute)", "rush": "Rush ({} per minute)"},
           "failures": {"database": "The database stops", "models": "The model server stops", "busy": "Too many customers", "service": "The service itself stops"},
           "gone": "No connection for a moment, and the page says this", "range": "{} (range {} to {})",
           "note": "The normal hour is on the left, and the rush starts at about 23:31. Look at the diagram “Queue”: the green line often reaches its limit of 4 in the rush. In “Requests per minute”, the yellow area shows the refused customers. Prometheus calculates its totals from samples, so it shows 88.1 requests and not the exact 92."},
    "ru": {"title": "Спринт 4: Продакшн", "time": "Время, с", "phases": ["Модель: выбор", "Поиск справки", "Модель: ответ", "Самопроверка"],
           "threads": ["Время для обращения, с", "Клиенты с ответом", "Клиенты, отклонённые сразу", "Самое долгое время ответа, с"],
           "slots": {1: "1 слот", 2: "2 слота"}, "rate": "Клиентов в минуту", "until": "Среднее время до ответа, с",
           "tip": "{}, {} клиентов в минуту: {} с", "load": {"normal": "Обычный час ({} в минуту)", "rush": "Наплыв ({} в минуту)"},
           "failures": {"database": "Останавливается база данных", "models": "Останавливается сервер модели", "busy": "Слишком много клиентов", "service": "Останавливается сам сервис"},
           "gone": "Короткое время нет соединения, и страница об этом сообщает", "range": "{} (диапазон от {} до {})",
           "note": "Слева — обычный час, наплыв начинается примерно в 23:31. Посмотрите на график “Queue”: во время наплыва зелёная линия часто достигает своего предела 4. На графике “Requests per minute” жёлтая область — отклонённые клиенты. Prometheus вычисляет суммы по отдельным замерам, поэтому показывает 88,1 запроса, а не точные 92."},
}
ARROW = ('<defs><marker id="arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" orient="auto">'
         '<path d="M0,0L8,4L0,8z" fill="var(--muted)"/></marker></defs>')


def rows(name: str) -> list[dict]:
    return [json.loads(line) for line in open(RESULTS / f"{name}.jsonl")]


def html_rows(table: list[list]) -> str:
    """The first column is text, the others are numbers."""
    return "\n".join("<tr>" + "".join(f"<td{'' if i == 0 else ' class=n'}>{c}</td>" for i, c in enumerate(r)) + "</tr>" for r in table)


def arrow(x1, y1, x2, y2, dash="") -> str:
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="var(--muted)" stroke-width="1.5"{dash} marker-end="url(#arrow)"/>')


def system(lang: str) -> str:
    """Figure 1."""
    T = {"en": ("Customer", ["Web page"], ["Queue", "2 slots, 4 places"], ["Agent", "with self-check"], ["Model server", "2 slots on the GPU"],
                ["Vector database"], ["Support team", "tickets"], ["Prometheus", "numbers, alerts"], ["Grafana", "dashboard"], ["Request log", "30 days"], "containers"),
         "ru": ("Клиент", ["Веб-страница"], ["Очередь", "2 слота, 4 места"], ["Агент", "с самопроверкой"], ["Сервер модели", "2 слота на GPU"],
                ["Векторная база"], ["Поддержка", "обращения"], ["Prometheus", "числа, оповещения"], ["Grafana", "панель"], ["Журнал запросов", "30 дней"], "контейнеры")}[lang]

    def box(x, y, w, lines_, kind="soft"):
        fill, ink = ("var(--s1)", "#fff") if kind == "model" else (f"var(--{'bg' if kind == 'open' else 'soft'})", "var(--text)")
        dy = 27 if len(lines_) == 1 else 20
        text = "".join(f'<text x="{x + w / 2}" y="{y + dy + 17 * i}" text-anchor="middle" style="fill:{ink};font-size:{13 - 1.5 * i}px">{esc(t)}</text>'
                       for i, t in enumerate(lines_))
        return f'<rect x="{x}" y="{y}" width="{w}" height="46" rx="6" fill="{fill}" stroke="var(--{"s1" if kind == "model" else "line"})"/>{text}'

    out = [ARROW, '<path d="M122,22H604V79H758V258H122z" fill="none" stroke="var(--muted)" stroke-dasharray="2 4"/>',
           f'<text x="132" y="250">{T[10]}</text>',
           box(2, 50, 92, [T[0]], "open"), box(136, 50, 104, T[1]), box(272, 50, 130, T[2]), box(434, 50, 146, T[3]), box(618, 20, 130, T[4], "model"),
           box(618, 92, 130, T[5]), box(2, 186, 104, T[6], "open"), box(136, 186, 130, T[9]), box(292, 186, 138, T[7]), box(456, 186, 124, T[8]),
           arrow(95, 73, 134, 73), arrow(241, 73, 270, 73), arrow(403, 73, 432, 73), arrow(581, 64, 616, 48), arrow(581, 82, 616, 108),
           arrow(170, 97, 84, 184), arrow(355, 97, 230, 184), arrow(361, 97, 361, 184), arrow(431, 209, 454, 209),
           '<path d="M518,233v36H54v-34" fill="none" stroke="var(--muted)" stroke-width="1.5" stroke-dasharray="5 4" marker-end="url(#arrow)"/>']
    return f'<svg viewBox="0 0 760 276" role="img">{"".join(out)}</svg>'


def batching(lang: str) -> str:
    """Figure 2: four requests with the lengths 3, 8, 6 and 3 in two slots."""
    T = {"en": ("Static batching", "Continuous batching", "Slot", "waits", "Time"),
         "ru": ("Статический батчинг", "Непрерывный батчинг", "Слот", "ждёт", "Время")}[lang]
    unit, left, colours = 44, 70, ("s1", "s2", "s3", "mid")
    static = [(0, 0, 3, 0), (1, 0, 8, 1), (0, 8, 6, 2), (1, 8, 3, 3)]
    moving = [(0, 0, 3, 0), (1, 0, 8, 1), (0, 3, 6, 2), (1, 8, 3, 3)]
    idle = [(0, 3, 5), (1, 11, 3)]
    out = [ARROW]
    for top, title, jobs, gaps in ((24, T[0], static, idle), (134, T[1], moving, [])):
        out.append(f'<text class="v" x="{left}" y="{top - 8}">{title}</text>')
        out += [f'<text x="{left - 10}" y="{top + 20 + 34 * s}" text-anchor="end">{T[2]} {s + 1}</text>' for s in (0, 1)]
        out += [f'<rect x="{left + unit * a}" y="{top + 34 * s}" width="{unit * n - 2}" height="28" rx="4" fill="none" stroke="var(--line)" stroke-dasharray="4 3"/>'
                f'<text x="{left + unit * (a + n / 2)}" y="{top + 19 + 34 * s}" text-anchor="middle">{T[3]}</text>' for s, a, n in gaps]
        for s, a, n, c in jobs:
            ink = {"s1": "#fff", "mid": "var(--text)"}.get(colours[c], "#191919")
            out.append(f'<rect x="{left + unit * a}" y="{top + 34 * s}" width="{unit * n - 2}" height="28" rx="4" fill="var(--{colours[c]})"/>'
                       f'<text x="{left + unit * a + 12}" y="{top + 19 + 34 * s}" style="fill:{ink};font-weight:600">{c + 1}</text>')
    out += [arrow(left, 216, left + 14 * unit, 216), f'<text x="{left + 14 * unit + 6}" y="220">{T[4]}</text>']
    return f'<svg viewBox="0 0 760 228" role="img">{"".join(out)}</svg>'


COLOUR = {"model": 1, "self-check": 3, "read image": 1}  # tools: 2


def trace(L: dict, num, spans: list[dict], end: float) -> str:
    """One request as a timeline: one row for each phase."""
    left, w, step = 150, 560, 30
    x = lambda s: left + w * s / end
    top, height = 8, len(spans) * step
    ticks = range(0, int(end) + 1, 2)
    out = [f'<line class="grid" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top}" y2="{top + height}"/>'
           f'<text x="{x(t):.1f}" y="{top + height + 18}" text-anchor="middle">{t}</text>' for t in ticks]
    for i, s in enumerate(spans):
        y, name = top + i * step + 4, L["phases"][i]
        width = max(w * s["seconds"] / end, 2)
        out.append(f'<text x="{left - 10}" y="{y + 16}" text-anchor="end">{esc(name)}</text>'
                   f'<rect x="{x(s["start"]):.1f}" y="{y}" width="{width:.1f}" height="22" rx="4" fill="var(--s{COLOUR.get(s["name"], 2)})" '
                   f'data-tip="{esc(name)}: {num(s["seconds"], 1)} s"/>'
                   f'<text class="v" x="{x(s["start"]) + width + 6:.1f}" y="{y + 16}">{num(s["seconds"], 1)}</text>')
    out.append(f'<text x="{left + w / 2}" y="{top + height + 38}" text-anchor="middle">{esc(L["time"])}</text>')
    return f'<svg viewBox="0 0 760 {top + height + 46}" role="img">{"".join(out)}</svg>'


def curves(series: dict[str, list[tuple]], points: dict[str, list[tuple]], x_max, y_max, y_ticks, x_label, y_label, tip) -> str:
    """Lines from a simulation, and larger points from real measurements in the same colour."""
    left, top, h, w = 44, 34, 260, 690
    px, py = lambda x: left + w * x / x_max, lambda y: top + h - h * min(y, y_max) / y_max
    out = [axes(w, h, left, top, y_max, y_ticks, y_label)]
    out += [f'<text x="{px(x):.1f}" y="{top + h + 20}" text-anchor="middle">{x}</text>' for x in range(0, x_max + 1, 2)]
    for i, (name, line) in enumerate(series.items()):
        line = [p for p in line if p[1] <= y_max]
        out.append(f'<polyline fill="none" stroke="var(--s{i + 1})" stroke-width="2" points="{" ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in line)}"/>')
        out += [f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="3" class="f{i + 1}" data-tip="{esc(tip(name, x, y))}"/>' for x, y in line]
        out += [f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="8" fill="var(--s{i + 1})" stroke="var(--bg)" stroke-width="2" data-tip="{esc(tip(name, x, y))}"/>'
                for x, y in points.get(name, [])]
    out.append(f'<text x="{left + w / 2}" y="{top + h + 42}" text-anchor="middle">{esc(x_label)}</text>')
    return f'<svg viewBox="0 0 760 {top + h + 50}" role="img">{"".join(out)}</svg>'


def slot_values(L: dict, num) -> dict:
    """Section 4.2."""
    total = {r["slots"]: r for r in rows("slots_total")}
    part = {n: [r for r in rows("slots") if r["slots"] == n] for n in total}
    rate = {n: 60 * r["answers"] / r["wall_s"] for n, r in total.items()}
    write = {r["slots"]: r["tokens"] / r["wall_s"] for r in rows("write")}
    server = next(r for r in rows("server") if r["label"] == "f16_1")
    f1 = {n: [token_f1(r["text"], r["reference"]) for r in p] for n, p in part.items()}
    usual = [r for r in part[1] if [s["name"] for s in r["spans"]] == ["model", "search_help", "model", "self-check"]]
    typical = sorted(usual, key=lambda r: r["seconds"])[len(usual) // 2]
    in_model = sum(s["seconds"] for r in part[1] for s in r["spans"] if s["name"] in ("model", "self-check"))
    return {
        "rows_slots": html_rows([[n, num(rate[n], 1), num(mean(r["seconds"] for r in p), 1), num(max(r["seconds"] for r in p), 1)] for n, p in part.items()]),
        "gain_2": num(100 * (rate[2] / rate[1] - 1), 0), "capacity": num(rate[2], 1), "free_gb": num(min(total[2]["free_gb"]), 1),
        "write_1": num(write[1], 0), "write_2": num(write[2], 0), "write_4": num(write[4], 0),
        "read_s": num(server["read_s"], 0), "write_s": num(server["write_s"], 0),
        "fig_trace": trace(L, num, typical["spans"], 10), "model_share": num(100 * in_model / sum(r["seconds"] for r in part[1]), 0),
        "same_text": sum(a["text"] == b["text"] for a, b in zip(part[1], part[2])),
        "same_outcome": sum(monitor.outcome(a) == monitor.outcome(b) for a, b in zip(part[1], part[2])),
        "f1_1": num(mean(f1[1])), "f1_2": num(mean(f1[2])),
        "f1_diff": L["range"].format(*map(num, mean_ci([b - a for a, b in zip(f1[1], f1[2])]))),
        **{f"embed_{n}": num(median(r["texts"] / r["seconds"] for r in rows("embed") if r["size"] == n), 0) for n in (1, 64)},
    }


def load_values(L: dict, num) -> dict:
    """Sections 4.1 and 4.3."""
    def design(queue: bool) -> list:
        part = [r for r in rows("threads") if r["queue"] == queue]
        answers = [r for r in part if r["path"] == "/answer"]
        return [num(next(r["seconds"] for r in part if r["path"] == "/tickets"), 1), sum(not r["busy"] for r in answers),
                sum(r["busy"] for r in answers), num(max(r["seconds"] for r in answers), 1)]
    old, new = design(False), design(True)
    simulated = rows("simulate")
    free = {n: [(r["rate"], r["mean"]) for r in simulated if r["slots"] == n and r["limit"] is None] for n in (1, 2)}
    load, table, median_s, real_rate = rows("load"), [], {}, {}
    for label in ("normal", "rush"):
        part = [r for r in load if r["label"] == label]
        times = sorted(r["seconds"] for r in part if r["status"] == 200)
        median_s[label], real_rate[label] = median(times), 60 * len(part) / max(r["at"] for r in part)
        table.append([L["load"][label].format(num(real_rate[label], 1)), len(part), len(times), len(part) - len(times),
                      num(median_s[label], 1), num(times[int(0.95 * len(times))], 1)])
    real = [(real_rate["normal"], mean(r["seconds"] for r in load if r["label"] == "normal"))]
    return {
        "ticket_old": old[0], "rows_threads": html_rows([list(r) for r in zip(L["threads"], old, new)]), "threads_busy": new[2],
        "fig_load": legend(L["slots"].values()) + curves({L["slots"][n]: free[n] for n in (1, 2)}, {L["slots"][2]: real}, 8, 60, (0, 20, 40, 60),
                                                         L["rate"], L["until"], lambda n, x, y: L["tip"].format(n, num(x, 1), num(y, 0))),
        "sim_5_1": num(dict(free[1])[5], 0), "sim_5_2": num(dict(free[2])[5], 0), "sim_75": num(dict(free[2])[7.5], 0),
        "rows_load": html_rows(table), "normal_n": table[0][1], "normal_ok": table[0][2], "normal_s": table[0][4], "rush_n": table[1][1], "rush_refused": table[1][3],
        "rush_max": num(max(r["seconds"] for r in load if r["status"] == 200 and r["label"] == "rush") + 0.5, 0),
        "rows_limit": html_rows([[r["limit"], num(100 * r["refused"], 0), num(r["mean"], 0), num(r["p95"], 0)]
                                 for r in simulated if r["limit"] is not None and r["rate"] == 16]),
    }


def failure_values(L: dict, num) -> dict:
    """Section 4.4."""
    found = {(r["case"], r["step"]): r for r in rows("failures")}
    busy = [r["seconds"] for r in rows("load") if r["status"] == 503]
    line = lambda name, text, reply, ready: f"<tr><td>{L['failures'][name]}</td><td>{esc(text)}</td><td class=n>{reply}</td><td class=n>{ready}</td></tr>"
    seen = lambda name: (found[name, "during"]["text"], num(found[name, "during"]["seconds"], 1), num(found[name, "ready again"]["seconds"], 0))
    return {"rows_failures": "\n".join([
        line("database", *seen("database")), line("models", *seen("models")), line("busy", service.BUSY, num(median(busy), 1), "—"),
        line("service", L["gone"], "—", num(found["service", "ready again"]["seconds"], 0))]),
        "alert_s": num(found["models", "alert"]["seconds"], 0), "restart_s": num(found["models", "after"]["seconds"], 0)}


def render(lang: str) -> str:
    L = LABELS[lang]
    num, _, _ = number_format(lang)
    values = {"title": L["title"], "system": system(lang), "batching": batching(lang), "keep_days": monitor.KEEP_DAYS, "max_waiting": service.MAX_WAITING,
              "dashboard": base64.b64encode((RESULTS / "dashboard.png").read_bytes()).decode(), "dashboard_note": L["note"]}
    return build_page(4, lang, values | slot_values(L, num) | load_values(L, num) | failure_values(L, num))


if __name__ == "__main__":
    for lang in ("en", "ru"):
        (HERE / f"sprint4_{lang}.html").write_text(render(lang))
