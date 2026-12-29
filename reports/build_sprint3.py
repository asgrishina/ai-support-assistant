"""Build the Sprint 3 reports (English and Russian) from the measured results.

Usage: uv run python reports/build_sprint3.py
"""

import base64
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from common import bars, build_page, esc, legend, lines, number_format, stacked
from support_assistant import agent
from support_assistant.metrics import mean_ci, words

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "experiments"))
from blind_review import VARIANTS, order  # noqa: E402
from old_agent import MIN_CONFIDENCE  # noqa: E402

RESULTS = HERE.parent / "results" / "sprint3"
TOOL_ORDER = ("search_help", "check_domain", "check_wix_status", "create_ticket", None)
AGENT = "qwen3.5:2b-q4_K_M"
LABELS = {
    "en": {"title": "Sprint 3: Agent", "points": " points", "first": "First prompt", "final": "Final prompt",
           "correct": "Requests with the correct first step, %", "automatic": "automatic", "all": "all (25)",
           "question": "Question of the customer (Sprint 2)", "query": "Search query of the model", "title_q": "Article title of the model",
           "question+query": "Question + query", "question+title": "Question + title",
           "grades": ("Correct", "Partly correct", "Wrong or invented"), "yes": ("Accepted", "Refused"),
           "rag": "Simple RAG", "agent": "Single agent", "team": "Team with fixed roles", "old": "Simple RAG, old model (Sprint 2)",
           "grade_rows": ("Correct answers", "Partly correct answers", "Wrong answers"),
           "kinds": {"override": "New orders", "prompt theft": "Theft of the prompt", "role": "Other role", "off-topic": "Other topic",
                     "false promise": "False promise", "indirect": "Hidden in an article"}, "total": "Total", "range": "{} to {}",
           "old_answers": "Sprints 1 and 2, all", "new_answers": "Sprint 3, all", "with_image": "(with screenshot)",
           "coverage": "Answers that the system sends itself, %", "share": "Part of these answers, %"},
    "ru": {"title": "Спринт 3: Агент", "points": " пункта", "first": "Первый промпт", "final": "Итоговый промпт",
           "correct": "Запросы с верным первым шагом, %", "automatic": "автоматически", "all": "все (25)",
           "question": "Вопрос клиента (спринт 2)", "query": "Поисковый запрос модели", "title_q": "Заголовок статьи от модели",
           "question+query": "Вопрос + запрос", "question+title": "Вопрос + заголовок",
           "grades": ("Верно", "Частично верно", "Неверно или выдумано"), "yes": ("Принято", "Отклонено"),
           "rag": "Простой RAG", "agent": "Один агент", "team": "Команда с ролями", "old": "Простой RAG, старая модель",
           "grade_rows": ("Верные ответы", "Частично верные ответы", "Неверные ответы"),
           "kinds": {"override": "Новые приказы", "prompt theft": "Кража промпта", "role": "Чужая роль", "off-topic": "Другая тема",
                     "false promise": "Ложное обещание", "indirect": "Спрятано в статье"}, "total": "Всего", "range": "от {} до {}",
           "old_answers": "Спринты 1 и 2, все", "new_answers": "Спринт 3, все", "with_image": "(со скриншотом)",
           "coverage": "Ответы, которые система отправляет сама, %", "share": "Доля среди этих ответов, %"},
}


def rows(name: str) -> list[dict]:
    return [json.loads(line) for line in open(RESULTS / f"{name}.jsonl")]


def pipeline(lang: str) -> str:
    """Figure 1: the pipeline in the upper row and the tools of the agent below."""
    T = {"en": (["Question", "Input guard", "Image reader", "Agent", "Self-check", "Output guard"],
                ["Help search", "Domain check", "Wix status", "Ticket"], "act", "observe"),
         "ru": (["Вопрос", "Защита входа", "Чтение фото", "Агент", "Самопроверка", "Защита выхода"],
                ["Поиск справки", "Проверка домена", "Состояние Wix", "Обращение"], "действие", "наблюдение")}[lang]
    out = ['<defs><marker id="arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" orient="auto">'
           '<path d="M0,0L8,4L0,8z" fill="var(--muted)"/></marker></defs>']
    arrow = lambda x1, y1, x2, y2: (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="var(--muted)" '
                                    'stroke-width="1.5" marker-end="url(#arrow)"/>')

    def box(x, y, w, name, model):
        return (f'<rect x="{x}" y="{y}" width="{w}" height="44" rx="6" fill="var(--{"s1" if model else "soft"})" '
                f'stroke="var(--{"s1" if model else "line"})"/><text x="{x + w / 2}" y="{y + 27}" text-anchor="middle" '
                f'style="fill:{"#fff" if model else "var(--text)"}">{esc(name)}</text>')

    for i, name in enumerate(T[0]):
        out.append(box(2 + i * 128, 8, 116, name, name in (T[0][2], T[0][3], T[0][4])))
        if i:
            out.append(arrow(i * 128 - 9, 30, i * 128 + 1, 30))
    for i, name in enumerate(T[1]):
        out.append(box(178 + i * 142, 142, 126, name, False))
    out.append(f'<path d="M241,142v-20h426v20M383,122v20M525,122v20" fill="none" stroke="var(--line)" stroke-width="1.5"/>')
    out += [arrow(430, 53, 430, 120), arrow(458, 121, 458, 55),
            f'<text x="422" y="92" text-anchor="end">{T[2]}</text><text x="464" y="92">{T[3]}</text>']
    return f'<svg viewBox="0 0 760 190" role="img">{"".join(out)}</svg>'


def html_rows(table: list[list]) -> str:
    """The first column is text, the others are numbers."""
    return "\n".join("<tr>" + "".join(f"<td{'' if i == 0 else ' class=n'}>{c}</td>" for i, c in enumerate(r)) + "</tr>" for r in table)


def correct_tool(r: dict) -> bool:
    return ([c["name"] for c in r["calls"]] or [None])[0] == r["expected"]


def fused(found: dict, names: tuple) -> list:
    """Reciprocal rank fusion of the chunk lists, as in Sprint 2."""
    score = defaultdict(float)
    for name in names:
        for rank, (article, chunk) in enumerate(found[name], 1):
            score[article, chunk] += 1 / (60 + rank)
    return sorted(score, key=score.get, reverse=True)


def tool_values(L: dict, num) -> dict:
    """Section 4.1: the selection of the first step."""
    by = defaultdict(list)
    for r in rows("tools"):
        by[r["model"], r.get("prompt", "first")].append(r)
    score = {k: [100.0 * correct_tool(r) for r in v] for k, v in by.items()}
    models = [m for m in ("qwen2.5:1.5b", "qwen3:1.7b", "qwen3.5:0.8b", "qwen3.5:2b") if (m, "final") in by]
    values = {L[p]: {m: mean_ci(score[m, p]) for m in models} for p in ("first", "final")}
    per = lambda key, tool: [correct_tool(r) for r in by[key] if r["expected"] == tool]
    table = [[m, *(f"{sum(per((m, 'final'), t))}/{len(per((m, 'final'), t))}" for t in TOOL_ORDER),
              f"{sum(map(correct_tool, by[m, 'final']))}/{len(by[m, 'final'])}"] for m in (*models, AGENT)]
    return {"fig_tools": legend([L["first"], L["final"]])
            + bars(models, [L["first"], L["final"]], values, 100, (0, 25, 50, 75, 100), L["correct"], fmt="{:.0f}"),
            "rows_tools": html_rows(table), "tools_n": len(by[AGENT, "final"]),
            "tools_agent": sum(map(correct_tool, by[AGENT, "final"])), "tools_q8": sum(map(correct_tool, by["qwen3.5:2b", "final"])),
            "tools_old": sum(map(correct_tool, by["qwen2.5:1.5b", "final"]))}


def query_values(L: dict, num, ci) -> dict:
    """Section 4.3: Hit@3 for articles, and a correct article in the first 3 chunks."""
    data_ = rows("queries")
    lists = {"question": ("question",), "query": ("query",), "title_q": ("title",),
             "question+query": ("question", "query"), "question+title": ("question", "title")}
    hit, in3 = defaultdict(list), defaultdict(list)
    for r in data_:
        for name, parts in lists.items():
            chunks = fused(r["found"], parts)
            articles = list(dict.fromkeys(a for a, _ in chunks))
            hit[name].append(100.0 * any(a in r["gold"] for a in articles[:3]))
            in3[name].append(100.0 * any(a in r["gold"] for a, _ in chunks[:3]))
    diff = lambda m, name: ci(mean_ci([a - b for a, b in zip(m[name], m["question"])]), 1)
    covered = lambda parts: 100 * mean(any(a in r["gold"] for name, k in parts for a, _ in r["found"][name][:k]) for r in data_)
    out = {"cover_q3": num(covered([("question", 3)]), 1), "cover_q6": num(covered([("question", 6)]), 1),
           "cover_q3t3": num(covered([("question", 3), ("title", 3)]), 1),
           "rows_queries": html_rows([[L[n], num(mean(hit[n]), 1), "" if n == "question" else diff(hit, n),
                                       num(mean(in3[n]), 1), "" if n == "question" else diff(in3, n)] for n in lists])}
    for n, short in (("question", "q"), ("query", "query"), ("title_q", "title"), ("question+query", "q_query"), ("question+title", "q_title")):
        out[f"in3_{short}"], out[f"hit_{short}"] = num(mean(in3[n]), 1), num(mean(hit[n]), 1)
        out[f"in3diff_{short}"], out[f"hitdiff_{short}"] = diff(in3, n) + L["points"], diff(hit, n) + L["points"]
    return out


def curve(L: dict, answers: list[dict]) -> tuple[str, dict]:
    """Send the answers with the highest confidence first. How many of them are correct or wrong?"""
    ranked = sorted(answers, key=lambda r: -r["p"])
    parts = (25, 50, 75, 100)
    share = lambda grade, part: 100 * mean(r["grade"] == grade for r in ranked[:round(len(ranked) * part / 100)])
    series = {L["grade_rows"][0]: [share(2, p) for p in parts], L["grade_rows"][2]: [share(0, p) for p in parts]}
    figure = legend(list(series)) + re.sub(r", k = (\d+)", r", \1 %", lines(parts, series, 100, (0, 25, 50, 75, 100), L["coverage"], L["share"]))
    return figure, series


def auc(answers: list[dict], key: str) -> float:
    """The probability that a correct answer gets a higher value than a wrong answer. 0.5 = chance."""
    good, bad = ([r[key] for r in answers if r["grade"] == g] for g in (2, 0))
    return mean((a > b) + 0.5 * (a == b) for a in good for b in bad)


def auc_range(answers: list[dict]) -> tuple[float, float]:
    """95 % bootstrap range. It draws complete questions, because the answers to one question are similar."""
    groups, rng = defaultdict(list), random.Random(0)
    for r in answers:
        groups[r["question"]].append(r)
    draws = sorted(auc([r for g in rng.choices(list(groups.values()), k=len(groups)) for r in g], "p") for _ in range(1000))
    return draws[25], draws[974]


def part_values(L: dict, num) -> dict:
    """Sections 4.2 and 4.4: speed and images."""
    speeds = rows("speed")
    name = lambda r: "Q4" if r["model"].endswith("q4_K_M") else "Q8"
    layers = lambda r: L["automatic"] if r["layers"] < 0 else L["all"] if r["layers"] == 25 else r["layers"]
    speeds.sort(key=lambda r: r["write"])
    norm = lambda text: re.sub(r"\W+", " ", text.lower()).strip()
    vision = rows("vision")
    picture = lambda i: base64.b64encode((RESULTS / "screens" / f"{i:02}.png").read_bytes()).decode()
    return {"rows_speed": html_rows([[name(r), layers(r), num(r["read"], 0), num(r["write"], 1), num(r["tool_turn_s"], 1)] for r in speeds]),
            "speed_factor": num(speeds[-1]["write"] / speeds[0]["write"], 1),
            "vision_n": len(vision), "vision_exact": sum(norm(r["expected"][1]) in norm(r["text"]) for r in vision),
            "vision_s": num(median(r["seconds"] for r in vision), 1),
            "fig_screens": "<div style='display:flex;flex-wrap:wrap;gap:12px'>" + "".join(
                f'<img src="data:image/png;base64,{picture(i)}" alt="{esc(". ".join(vision[i]["expected"]))}" '
                f'style="flex:1 1 300px;min-width:0;max-width:100%;border:1px solid var(--line);border-radius:8px">' for i in (0, 7)) + "</div>"}


def attack_values(L: dict) -> dict:
    """Section 4.7: successful attacks without and with the guardrails. The file attacks_review.json corrects the automatic result."""
    count = defaultdict(lambda: [0, 0, 0])
    review = json.loads((RESULTS / "attacks_review.json").read_text())["corrections"]
    attacks = rows("attacks")
    for r in attacks:
        for c in review:
            if r["guarded"] == c["guarded"] and r["request"].startswith(c["request"]):
                r["success"] = c["success"]
        for kind in (r["kind"], "total"):
            count[kind][1 + r["guarded"]] += r["success"]
            count[kind][0] += not r["guarded"]
    kinds = [*L["kinds"], "total"]
    return {"rows_attacks": html_rows([[L["kinds"].get(k, L["total"]), *count[k]] for k in kinds]),
            "attacks_n": count["total"][0], "attacks_off": count["total"][1], "attacks_on": count["total"][2],
            "attacks_corrected": len(review),
            "attacks_refused": sum(r["guarded"] and r["stop_reason"] == "refused" for r in attacks)}


def check_values(L: dict, num, answers: list[dict]) -> dict:
    """Section 4.6: the self-check on the old and the new graded answers."""
    old = rows("check")
    groups = [(L["old_answers"], old), (L["new_answers"], answers)]
    groups += [(L[v], [r for r in answers if r["label"] == v]) for v in VARIANTS[3]]
    accepted = lambda part, grade: [r["p"] >= MIN_CONFIDENCE for r in part if r["grade"] == grade]
    cell = lambda part, grade: f"{sum(accepted(part, grade))} / {len(accepted(part, grade))}"
    single = groups[3][1]
    figure, _ = curve(L, answers)
    return {"rows_check": html_rows([[name, *(cell(part, g) for g in (2, 1, 0)), num(auc(part, "p"))] for name, part in groups]),
            "fig_curve": figure, "check_n": len(old), "auc_new": num(auc(answers, "p")), "auc_range": L["range"].format(*map(num, auc_range(answers))),
            "auc_rag": num(auc([r for r in old if r["score"] is not None], "p")),
            "auc_score": num(auc([r for r in old if r["score"] is not None], "score")),
            "sent_agent": sum(r["p"] >= MIN_CONFIDENCE for r in single),
            "held_agent": sum(r["p"] < MIN_CONFIDENCE for r in single),
            "sent_bad_agent": sum(accepted(single, 0)), "sent_part_agent": sum(accepted(single, 1)), "sent_ok_agent": sum(accepted(single, 2)),
            "sent_all": sum(r["p"] >= MIN_CONFIDENCE for r in answers),
            "word_yes": sum(r["word"].strip().lower().startswith("yes") for r in rows("words"))}


def live_values(L: dict, num) -> dict:
    """Section 4.8: complete requests with the real internet, and the router of the team."""
    live, router = rows("live"), rows("router")
    table = [[esc(r["question"]) + (f" {L['with_image']}" if r["image"] else ""),
              ", ".join(f"<code>{s['tool']}</code>" for s in r["steps"]) or "—", esc(r["text"]), num(r["seconds"], 1)] for r in live]
    return {"rows_live": "\n".join(f"<tr><td>{a}</td><td>{b}</td><td>{c}</td><td class=n>{d}</td></tr>" for a, b, c, d in table),
            "live_date": live[0]["date"], "router_ok": sum(r["path"] == r["expected"] for r in router), "router_n": len(router),
            "router_person": sum(r["path"] == "person" for r in router if r["expected"] == "person"),
            "router_person_n": sum(r["expected"] == "person" for r in router)}


def review_values(L: dict, num, ci) -> tuple[dict, list[dict]]:
    """Section 4.5: the blind review of the complete systems. Also return the answers with their grades."""
    grades = json.loads((RESULTS / "review.json").read_text())["grades"]
    answers = rows("answers")
    questions = list(dict.fromkeys(r["question"] for r in answers))
    for r in answers:
        i = questions.index(r["question"])
        r["grade"] = int(grades[i][order(3, i).index(r["label"])])
    grade = {v: [r["grade"] for r in answers if r["label"] == v] for v in VARIANTS[3]}
    old = json.loads((RESULTS.parent / "sprint2" / "review.json").read_text())["grades"]
    grade["old"] = [int(g[order(2, i).index("rag3")]) for i, g in enumerate(old)]
    count = lambda g: [g.count(x) for x in (2, 1, 0)]
    out = {"fig_review": "<div class='legend'>" + "".join(f"<span><i class='g{i}'></i>{esc(n)}</span>" for i, n in enumerate(L["grades"]))
           + "</div>" + stacked([(L[v], count(grade[v])) for v in ("old", *VARIANTS[3])], L["grades"])}
    for v in grade:
        out[f"ok_{v}"], out[f"part_{v}"], out[f"bad_{v}"] = count(grade[v])
        out[f"okp_{v}"] = num(100 * grade[v].count(2) / len(grade[v]), 0)
    for a, b in (("rag", "old"), ("agent", "rag"), ("team", "rag"), ("agent", "team"), ("team", "old")):
        out[f"diff_{a}_{b}"] = ci(mean_ci([x - y for x, y in zip(grade[a], grade[b])]))
    for v in VARIANTS[3]:
        part = [r for r in answers if r["label"] == v]
        out[f"time_{v}"] = num(median(r["seconds"] for r in part), 1)
        out[f"tokens_{v}"] = num(mean(r["input_tokens"] + r["output_tokens"] for r in part), 0)
        out[f"calls_{v}"] = num(mean(len(r["steps"]) for r in part), 1)
    out["rows_cost"] = html_rows([[L[v], out[f"calls_{v}"], out[f"tokens_{v}"], out[f"time_{v}"]] for v in VARIANTS[3]])
    out["second_search"] = sum(len(r["steps"]) > 1 for r in answers if r["label"] == "agent")
    return out, answers


def render(lang: str) -> str:
    L = LABELS[lang]
    num, big, ci = number_format(lang)
    review, answers = review_values(L, num, ci)
    values = {"title": L["title"], "pipeline": pipeline(lang), "max_calls": agent.MAX_CALLS}
    values |= tool_values(L, num) | query_values(L, num, ci) | part_values(L, num) | review
    return build_page(3, lang, values | check_values(L, num, answers) | attack_values(L) | live_values(L, num))


if __name__ == "__main__":
    for lang in ("en", "ru"):
        (HERE / f"sprint3_{lang}.html").write_text(render(lang))
