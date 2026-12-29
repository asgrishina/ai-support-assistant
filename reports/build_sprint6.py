"""Build the final report (English and Russian) from the measured results.

Usage: uv run python reports/build_sprint6.py
"""

import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from common import axes, build_page, esc, number_format, stacked
from support_assistant import agent, data, tools
from support_assistant.metrics import mean_ci

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "experiments"))
import blind_review  # noqa: E402
import sprint6  # noqa: E402

RESULTS = HERE.parent / "results"
LABELS = {
    "en": {"title": "AI support assistant: final report", "s": "s", "customer": "Customer", "assistant": "Assistant", "play": "Play again",
           "examples": {"help": "Help question", "domain": "Domain check", "doubt": "Doubtful answer", "attack": "Attack", "person": "Ask a person"},
           "phases": {"model": "Language model", "search_help": "Search", "check_domain": "Domain check", "check_wix_status": "Wix status",
                      "create_ticket": "Ticket", "self-check": "Self-check", "read image": "Read image"},
           "limit_y": "Wrong, % of the sent answers", "limit_x": "Sent answers, % of all answers", "limit_tip": "Limit {}: {} % sent, {} % of them wrong",
           "range": "{} ({} to {})", "of": "{} of {}", "verdict": {True: "Passed", False: "<b>Stopped</b>"},
           "versions": {"same": "The same version again", "live result": "The final version, with a correction", "old search": "Error 1: old search model", "no self-check": "Error 2: no self-check",
                        "short instructions": "Error 3: short instructions"},
           "grades": ("Correct", "Partly correct", "Wrong or invented"), "bars": ("First version: drafts", "Final system: drafts", "Final system: sent answers"),
           "final_rows": {"found": "The search finds a correct article", "ok": "Fully correct drafts", "bad": "Wrong or invented drafts",
                          "sent": "Answers that the customer gets", "sent_ok": "The customer gets a fully correct answer", "sent_bad": "The customer gets a wrong answer"}},
    "ru": {"title": "ИИ-ассистент поддержки: финальный отчёт", "s": "с", "customer": "Клиент", "assistant": "Ассистент", "play": "Показать снова",
           "examples": {"help": "Вопрос по справке", "domain": "Проверка домена", "doubt": "Сомнительный ответ", "attack": "Атака", "person": "Позвать человека"},
           "phases": {"model": "Языковая модель", "search_help": "Поиск", "check_domain": "Проверка домена", "check_wix_status": "Статус Wix",
                      "create_ticket": "Обращение", "self-check": "Самопроверка", "read image": "Чтение снимка"},
           "limit_y": "Неверные, % отправленных ответов", "limit_x": "Отправленные ответы, % всех ответов", "limit_tip": "Порог {}: отправлено {} %, из них неверно {} %",
           "range": "{} (от {} до {})", "of": "{} из {}", "verdict": {True: "Разрешён", False: "<b>Остановлен</b>"},
           "versions": {"same": "Та же версия ещё раз", "live result": "Итоговая версия с исправлением", "old search": "Ошибка 1: старая модель поиска", "no self-check": "Ошибка 2: нет самопроверки",
                        "short instructions": "Ошибка 3: короткие инструкции"},
           "grades": ("Верно", "Частично верно", "Неверно или выдумано"), "bars": ("Первая версия: черновики", "Итоговая: черновики", "Итоговая: отправлено"),
           "final_rows": {"found": "Поиск находит верную статью", "ok": "Полностью верные черновики", "bad": "Неверные или выдуманные черновики",
                          "sent": "Ответы, которые получает клиент", "sent_ok": "Клиент получает полностью верный ответ", "sent_bad": "Клиент получает неверный ответ"}},
}


def rows(name: str, sprint: int = 6) -> list[dict]:
    return [json.loads(line) for line in open(RESULTS / f"sprint{sprint}" / f"{name}.jsonl")]


def architecture(lang: str) -> str:
    """Figure 1: the online path, the offline path and the monitoring."""
    T = {"en": ("Online path: one question, about 10 seconds", "Offline path: 25 minutes", "Watching: all the time",
                "Customer page", "Queue", "Agent", "Self-check", "Contact filter", "Domain check", "Wix status", "Search", "Ticket",
                "live internet", "doubtful", "answer", "Help articles", "Clean, cut, vectors", "Index", "Numbers and log", "Dashboard, alerts",
                "Support team", "Release check", "before each new version", "only when the articles change"),
         "ru": ("Онлайн-путь: один вопрос, около 10 секунд", "Офлайн-путь: 25 минут", "Наблюдение: всё время",
                "Страница клиента", "Очередь", "Агент", "Самопроверка", "Фильтр контактов", "Проверка домена", "Статус Wix", "Поиск", "Обращение",
                "живой интернет", "сомнение", "ответ", "Статьи", "Очистка, векторы", "Индекс", "Числа и журнал", "Панель, тревоги",
                "Поддержка", "Проверка выпуска", "перед новой версией", "только при изменении статей")}[lang]
    out = ['<defs><marker id="tip6" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" orient="auto-start-reverse">'
           '<path d="M0,0L8,4L0,8z" fill="var(--muted)"/></marker></defs>']

    def band(y, h, name, x=0, title=12):
        out.append(f'<rect x="{x}" y="{y}" width="{760 - x}" height="{h}" rx="8" fill="var(--soft)"/>'
                   f'<text x="{x + title}" y="{y + 20}" style="font-weight:600">{esc(name)}</text>')

    def box(x, y, w, name, model=False):
        fill, ink, line = ("var(--s1)", "#fff", "var(--s1)") if model else ("var(--bg)", "var(--text)", "var(--line)")
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="40" rx="6" fill="{fill}" stroke="{line}"/>'
                   f'<text x="{x + w / 2}" y="{y + 25}" text-anchor="middle" style="fill:{ink}">{esc(name)}</text>')

    def line(d, both=False, dashed=False):
        out.append(f'<path d="{d}" fill="none" stroke="var(--muted)" stroke-width="1.5" marker-end="url(#tip6)"'
                   f'{" marker-start=" + chr(34) + "url(#tip6)" + chr(34) if both else ""}{" stroke-dasharray=" + chr(34) + "5 4" + chr(34) if dashed else ""}/>')
    note = lambda x, y, t, a="middle": out.append(f'<text x="{x}" y="{y}" text-anchor="{a}" style="font-size:12px">{esc(t)}</text>')

    band(0, 226, T[0])
    box(8, 54, 136, T[3]); box(172, 54, 78, T[4]); box(280, 54, 130, T[5], True); box(450, 54, 120, T[6], True); box(610, 54, 138, T[7])
    for a, b in ((144, 170), (250, 278), (410, 448), (570, 608)):
        line(f"M{a},74H{b}")
    line("M679,54V38H76V52")
    note(378, 34, T[14])
    line("M345,94V118H86V144"); line("M212,118V144"); line("M345,118V144"); line("M345,118H490V144"); line("M540,94V144")
    note(548, 122, T[13], "start")
    box(16, 146, 134, T[8]); box(164, 146, 98, T[9]); box(290, 146, 110, T[10]); box(460, 146, 110, T[11])
    note(143, 206, T[12])
    band(240, 84, T[1], 44)
    box(52, 272, 106, T[15]); box(180, 272, 134, T[16], True); box(336, 272, 100, T[17])
    note(530, 297, T[23], "start")
    line("M158,292H178"); line("M314,292H334"); line("M345,270V188", both=True)
    band(338, 84, T[2], title=40)
    box(12, 370, 128, T[18]); box(170, 370, 140, T[19]); box(340, 370, 110, T[20]); box(530, 370, 140, T[21])
    line("M140,390H168"); line("M310,390H338"); line("M22,226V368", dashed=True)
    line("M515,186V328H395V368")
    note(600, 362, T[22])
    return f'<svg viewBox="0 0 760 424" role="img">{"".join(out)}</svg>'


TRACE = """<style>
.tabs { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }
.tabs button { font: inherit; font-size: 15px; color: var(--text); background: var(--soft); border: 1px solid var(--line); border-radius: 6px; padding: 5px 12px; cursor: pointer; }
.tabs button[aria-pressed=true] { background: var(--s1); border-color: var(--s1); color: #fff; }
.tabs button:last-child { margin-left: auto; }
#trace .say { background: var(--soft); border-radius: 8px; padding: 10px 14px; margin: 0 0 12px; font-size: 16px; }
#trace .step { display: grid; grid-template-columns: 150px 1fr 52px; gap: 10px; align-items: center; font-size: 15px; margin: 6px 0; }
#trace .step div { height: 16px; }
#trace .step i { display: block; height: 16px; min-width: 2px; border-radius: 4px; background: var(--mid); }
#trace .step i.model { background: var(--s1); }
#trace .step b { text-align: right; font-weight: 400; font-variant-numeric: tabular-nums; }
@media (max-width: 560px) { #trace .step { grid-template-columns: 104px 1fr 46px; } }
</style>
<div id="trace"><div class="tabs"></div><p class="say ask"></p><div class="steps"></div><p class="say reply" style="margin-top:12px"></p></div>
<script>
(() => {
  const T = %s, box = document.getElementById('trace'), tabs = box.querySelector('.tabs'), steps = box.querySelector('.steps');
  const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
  let now = 0, timers = [];
  const show = play => {
    timers.forEach(clearTimeout); timers = [];
    const e = T.examples[now], total = e.seconds, speed = 1000 / 3;
    tabs.querySelectorAll('button[data-i]').forEach(b => b.setAttribute('aria-pressed', +b.dataset.i === now));
    box.querySelector('.ask').textContent = T.customer + ': ' + e.question;
    const reply = box.querySelector('.reply');
    reply.style.whiteSpace = 'pre-line';
    reply.textContent = T.assistant + ': ' + e.text;
    steps.replaceChildren(...e.spans.map(s => {
      const row = document.createElement('div'), name = document.createElement('span'), area = document.createElement('div'), bar = document.createElement('i'), time = document.createElement('b');
      row.className = 'step'; name.textContent = s.name; time.textContent = s.label; bar.className = s.model ? 'model' : '';
      bar.style.marginLeft = 100 * s.start / total + '%%'; bar.style.width = 100 * s.seconds / total + '%%';
      area.append(bar); row.append(name, area, time);
      if (play && !still) {
        row.style.opacity = 0; bar.style.width = 0;
        timers.push(setTimeout(() => { row.style.opacity = 1; bar.style.transition = 'width ' + s.seconds * speed + 'ms linear'; bar.style.width = 100 * s.seconds / total + '%%'; }, s.start * speed));
      }
      return row;
    }));
    reply.style.opacity = 1;
    if (play && !still) { reply.style.opacity = 0; timers.push(setTimeout(() => reply.style.opacity = 1, total * speed)); }
  };
  T.examples.forEach((e, i) => { const b = document.createElement('button'); b.dataset.i = i; b.textContent = e.name; b.onclick = () => { now = i; show(true); }; tabs.append(b); });
  const again = document.createElement('button'); again.textContent = T.play; again.onclick = () => show(true); tabs.append(again);
  show(false);
})();
</script>"""


def trace(lang: str, num) -> str:
    """Figure 2: recorded requests. The buttons select one, and the animation runs three times faster than the real request."""
    L = LABELS[lang]
    examples = [{"name": L["examples"][r["name"]], "question": r["question"], "text": r["text"], "seconds": r["seconds"],
                 "spans": [{"name": L["phases"][s["name"]] + (f" ({num(r['confidence'], 2)})" if s["name"] == "self-check" else ""),
                            "model": s["name"] in ("model", "self-check", "read image"), "start": s["start"], "seconds": s["seconds"],
                            "label": f"{num(s['seconds'], 1)} {L['s']}"} for s in r["spans"]]} for r in rows("examples")]
    texts = {"examples": examples, "customer": L["customer"], "assistant": L["assistant"], "play": L["play"]}
    return TRACE % json.dumps(texts, ensure_ascii=False).replace("</", "<\\/")


def percentile(values: list[float], part: float) -> float:
    return sorted(values)[min(len(values) - 1, int(part * len(values)))]


def limit_values(L: dict, num) -> dict:
    """Section 4.1."""
    found, saved = {}, rows("search")
    for mode in ("dense", "hybrid"):
        found[f"{mode}_6"] = num(100 * mean(r["hit"]["6"] for r in saved if r["mode"] == mode), 0)
    six = {r["question"]: r for r in rows("write", 5) if r["variant"] == "new+reminder"}
    ten = {r["question"]: r for r in rows("write") if r["variant"] == "new+reminder+10"}
    change = lambda key: mean_ci([ten[q][key] - six[q][key] for q in ten])
    points = rows("limit")
    x, y = lambda r: 60 + 660 * r["sent"] / r["n"], lambda r: 236 - 200 * (r["wrong"] / r["sent"]) / 0.2
    shown = [r for r in points if 0.2 <= r["limit"] <= 0.8]
    out = [axes(660, 200, 60, 36, 20, (0, 5, 10, 15, 20), L["limit_y"])]
    out += [f'<text x="{60 + 6.6 * t}" y="256" text-anchor="middle">{t}</text>' for t in (0, 20, 40, 60, 80, 100)]
    out.append(f'<text x="390" y="280" text-anchor="middle">{L["limit_x"]}</text>')
    out.append(f'<polyline fill="none" stroke="var(--s1)" stroke-width="2" points="{" ".join(f"{x(r):.1f},{y(r):.1f}" for r in shown)}"/>')
    for r in shown:
        chosen = r["limit"] == agent.MIN_CONFIDENCE
        tip = L["limit_tip"].format(num(r["limit"], 2), num(100 * r["sent"] / r["n"], 0), num(100 * r["wrong"] / r["sent"], 0))
        out.append(f'<circle class="f{2 if chosen else 1}" cx="{x(r):.1f}" cy="{y(r):.1f}" r="{8 if chosen else 5}" data-tip="{esc(tip)}"/>')
        if round(r["limit"] * 100) % 10 == 0:
            out.append(f'<text class="v" x="{x(r):.1f}" y="{y(r) - 14:.1f}" text-anchor="middle">{num(r["limit"], 1)}</text>')
    table = "\n".join(f"<tr><td class=n>{num(r['limit'], 2)}</td><td class=n>{r['sent']}</td><td class=n>{num(r['correct'], 0)}</td><td class=n>{num(r['wrong'], 0)}</td>"
                      f"<td class=n>{num(r['value'], 0)}</td><td class=n>{L['range'].format(*(num(v, 2) for v in r['change']))}</td></tr>" for r in shown)
    return found | {"fig_limit": f'<svg viewBox="0 0 760 290" role="img">{"".join(out)}</svg>', "rows_limit": table, "limit": num(agent.MIN_CONFIDENCE, 1),
                    "limit_n": points[0]["n"], "limit_judged": points[0]["n"] - 100, "cost": sprint6.WRONG_COSTS, "chunks": tools.CHUNKS,
                    "d_chunks": L["range"].format(*(num(v, 2) for v in change("judge"))), "s_chunks": num(change("seconds")[0], 1)}


def release_values(L: dict, num) -> dict:
    """Section 4.2."""
    saved, table = rows("release"), []
    base = {r["request"]: r for r in saved if r["label"] == "baseline"}
    for label, name in L["versions"].items():
        part, cells = [r for r in saved if r["label"] == label], []
        for metric, higher in sprint6.METRICS.items():
            low_high = mean_ci([float(r[metric]) - float(base[r["request"]][metric]) for r in part if r["kind"] == "question"])
            text = L["range"].format(*(num(round(v, 2) + 0.0, 2 if metric != "seconds" else 1) for v in low_high))
            cells.append(f"<b>{text}</b>" if (low_high[2] < 0 if higher else low_high[1] > 0) else text)
        hits = [r["success"] for r in part if r["kind"] == "attack"]
        cells.append(L["of"].format(sum(hits), len(hits)))
        verdict = L["verdict"][not sprint6.compare(part, saved)]
        table.append(f"<tr><td>{name}</td>" + "".join(f"<td class=n>{c}</td>" for c in cells) + f"<td>{verdict}</td></tr>")
    found = lambda label: sum(r["found"] for r in saved if r["label"] == label and r["kind"] == "question")
    return {"rows_release": "\n".join(table), "base_found": found("baseline"), "old_found": found("old search"),
            "open_attacks": sum(r["success"] for r in saved if r["label"] == "no self-check" and r["kind"] == "attack")}


def graded(sprint: int) -> dict:
    """{system: {question: grade}} from the blind review."""
    texts, grades = blind_review.answers(sprint), json.loads((RESULTS / f"sprint{sprint}" / "review.json").read_text())["grades"]
    out = defaultdict(dict)
    for i, q in enumerate(dict.fromkeys(q for _, q in texts)):
        for system, grade in zip(blind_review.order(sprint, i), grades[i]):
            out[system][q] = int(grade)
    return out


def final_values(L: dict, num) -> dict:
    """Sections 4.3 and 4.5."""
    urls, grade, part = {a["url"]: a["id"] for a in data.load("kb")}, graded(6), defaultdict(dict)
    for r in rows("final"):
        part[r["system"]][r["question"]] = r | {"found": bool({urls.get(s["url"]) for s in r["sources"]} & set(r["gold"])),
                                                "sent": r["confidence"] is None and r["system"] == "first" or (r["confidence"] or 0) >= agent.MIN_CONFIDENCE}
    questions = list(part["new"])
    value = {"found": lambda s, q: part[s][q]["found"], "ok": lambda s, q: grade[s][q] == 2, "bad": lambda s, q: grade[s][q] == 0,
             "sent": lambda s, q: part[s][q]["sent"], "sent_ok": lambda s, q: part[s][q]["sent"] and grade[s][q] == 2,
             "sent_bad": lambda s, q: part[s][q]["sent"] and grade[s][q] == 0}
    table, out = [], {}
    for name, f in value.items():
        a, b = ([100.0 * f(s, q) for q in questions] for s in ("first", "new"))
        out |= {f"first_{name}": round(mean(a)), f"new_{name}": round(mean(b))}
        table.append(f"<tr><td>{L['final_rows'][name]}</td><td class=n>{mean(a):.0f} %</td><td class=n>{mean(b):.0f} %</td>"
                     f"<td class=n>{L['range'].format(*(num(round(v) + 0.0, 0) for v in mean_ci([y - x for x, y in zip(a, b)])))}</td></tr>")
    counts = lambda items: [sum(g == k for g in items) for k in (2, 1, 0)]
    sent = [grade["new"][q] for q in questions if part["new"][q]["sent"]]
    bars = [(L["bars"][0], counts(grade["first"].values())), (L["bars"][1], counts(grade["new"].values())), (L["bars"][2], counts(sent))]
    legend = '<div class="legend">' + "".join(f'<span><i class="g{i}"></i>{esc(n)}</span>' for i, n in enumerate(L["grades"])) + "</div>"
    old = graded(5)["new"]
    both = [(old[r["question"]], (r["confidence"] or 0) >= agent.MIN_CONFIDENCE) for r in rows("final", 5) if r["system"] == "new"]
    both += [(grade["new"][q], part["new"][q]["sent"]) for q in questions]
    judged = {(r["system"], r["question"]): r["judge"] for r in rows("final_judge")}
    correct = lambda found: num(100 * mean(grade["new"][q] == 2 for q in questions if part["new"][q]["found"] == found), 0)
    errors = [part["new"][q] for q in questions if part["new"][q]["sent"] and grade["new"][q] == 0]
    out |= {"judge_first": num(mean(judged["first", q] for q in questions)), "judge_new": num(mean(judged["new", q] for q in questions)),
            "d_judge": L["range"].format(*(num(v) for v in mean_ci([judged["new", q] - judged["first", q] for q in questions]))),
            "ok_found": correct(True), "ok_missed": correct(False), "errors": len(errors), "errors_missed": sum(not r["found"] for r in errors)}
    n, share = len(both), lambda keep: round(1000 * sum(map(keep, both)) / len(both))
    sent_n = sum(s for _, s in both)
    return out | {"fig_final": legend + stacked(bars, L["grades"], len(questions)), "rows_final": "\n".join(table), "final_n": len(questions), "graded_total": 2 * len(questions),
                  "both_n": n, "both_ok": sum(g == 2 for g, _ in both), "both_bad": sum(g == 0 for g, _ in both), "both_sent": num(100 * sent_n / n, 0),
                  "both_wrong": sum(s and g == 0 for g, s in both), "both_sent_n": sent_n, "share_6": num(100 * len(errors) / sum(part["new"][q]["sent"] for q in questions), 0), "wrong_share": num(100 * sum(s and g == 0 for g, s in both) / sent_n, 0),
                  "handed": num(100 - 100 * sent_n / n, 0), "k_ok": share(lambda b: b[1] and b[0] == 2), "k_part": share(lambda b: b[1] and b[0] == 1),
                  "k_bad": share(lambda b: b[1] and b[0] == 0), "k_hand": share(lambda b: not b[1])}


def load_values(num) -> dict:
    """Section 4.4."""
    load = rows("load")
    seconds = [r["seconds"] for r in load if r["status"] == 200]
    restart = json.loads((RESULTS / "sprint6" / "restart.json").read_text())
    return {"load_n": len(load), "load_ok": len(seconds), "load_busy": sum(r["status"] == 503 for r in load), "load_errors": sum(r["status"] not in (200, 503) for r in load),
            "load_median": num(median(seconds), 1), "load_p95": num(percentile(seconds, 0.95), 0),
            "restart_ready": num(restart["ready"], 0), "restart_first": num(restart["first"], 0)}


def render(lang: str) -> str:
    L = LABELS[lang]
    num, big, _ = number_format(lang)
    values = limit_values(L, num) | release_values(L, num) | final_values(L, num) | load_values(num)
    values |= {"title": L["title"], "fig_system": architecture(lang), "fig_trace": trace(lang, num), "articles": big(len(data.load("kb")))}
    return build_page(6, lang, values)


if __name__ == "__main__":
    for lang in ("en", "ru"):
        (HERE / f"sprint6_{lang}.html").write_text(render(lang))
