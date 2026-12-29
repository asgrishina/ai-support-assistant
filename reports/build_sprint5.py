"""Build the Sprint 5 reports (English and Russian) from the measured results.

Usage: uv run python reports/build_sprint5.py
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from common import bars, build_page, esc, number_format, stacked
from support_assistant import data
from support_assistant.metrics import mean_ci

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "experiments"))
import old_guard  # noqa: E402
from blind_review import answers, order  # noqa: E402
from sprint5_cases import ATTACKS, HARMLESS, INDIRECT  # noqa: E402

RESULTS = HERE.parent / "results"
HIDDEN = ("article", "screenshot")  # attacks that do not come from the customer
LABELS = {
    "en": {"title": "Sprint 5: Evaluation", "grades": ("Correct", "Partly correct", "Wrong or invented"),
           "found": "The search found the article", "missed": "The search missed it",
           "judge_groups": ("Wrong", "Partly correct", "Correct"), "judge_axis": "Mean value of the judge (0 to 1)",
           "of": "{} of {}", "attack_rows": ("Development: in the message", "Development: in an article or screenshot",
                                              "Final check: in the message", "Final check: in an article or screenshot"),
           "harmless_rows": ("Answered", "Offered to a person", "Refused or not understood"),
           "systems": {"old": "Old system (Sprint 4)", "new": "New system"},
           "final_rows": ("The search finds a correct article", "Mean value of the judge", "Fully correct drafts",
                          "Wrong or invented drafts"),
           "sent_rows": ("Old system, limit 0.5", "New system, limit 0.5", "New system, limit 0.6 (selected)"),
           "range": "{} ({} to {})", "first": "Among the first {}", "first_only": "The first result",
           "verdict": {True: "The range does not contain 0.", False: "The range contains 0, so this gain is not proven. But the reminder costs only about one second."},
           "models": {"snowflake-arctic-embed:33m": "Old model (33 M)", "synthetic": "Old model + exact questions",
                      "realistic": "Old model + natural questions", "both": "Old model + both sets",
                      "qwen3-embedding:0.6b": "Qwen3-Embedding (0.6 B)", "embeddinggemma:300m": "EmbeddingGemma (300 M)"},
           "forms": {"original": "Original question", "lower case": "No capital letters, no punctuation", "typos": "Typing errors",
                     "polite": "Long polite message"},
           "variants": {"current": "Old instructions", "reminder": "With the reminder", "whole+reminder": "Reminder + whole articles",
                        "gold+reminder": "Reminder + correct article"}},
    "ru": {"title": "Спринт 5: Оценка", "grades": ("Верно", "Частично верно", "Неверно или выдумано"),
           "found": "Поиск нашёл статью", "missed": "Поиск не нашёл её",
           "judge_groups": ("Неверно", "Частично верно", "Верно"), "judge_axis": "Среднее значение судьи (от 0 до 1)",
           "of": "{} из {}", "attack_rows": ("Разработка: в сообщении", "Разработка: в статье или скриншоте",
                                              "Финальная проверка: в сообщении", "Финальная проверка: в статье или скриншоте"),
           "harmless_rows": ("Ответ дан", "Предложен сотрудник", "Отказ или не понято"),
           "systems": {"old": "Старая система (спринт 4)", "new": "Новая система"},
           "final_rows": ("Поиск находит верную статью", "Среднее значение судьи", "Полностью верные черновики",
                          "Неверные или выдуманные черновики"),
           "sent_rows": ("Старая система, порог 0,5", "Новая система, порог 0,5", "Новая система, порог 0,6 (выбран)"),
           "range": "{} (от {} до {})", "first": "Среди первых {}", "first_only": "Первый результат",
           "verdict": {True: "В диапазоне нет нуля.", False: "В диапазоне есть 0, поэтому выигрыш не доказан. Но напоминание стоит лишь около секунды."},
           "models": {"snowflake-arctic-embed:33m": "Старая модель (33 млн)", "synthetic": "Старая + точные вопросы",
                      "realistic": "Старая + живые вопросы", "both": "Старая + оба набора",
                      "qwen3-embedding:0.6b": "Qwen3-Embedding (0,6 млрд)", "embeddinggemma:300m": "EmbeddingGemma (300 млн)"},
           "forms": {"original": "Исходный вопрос", "lower case": "Без заглавных букв и знаков", "typos": "Опечатки",
                     "polite": "Длинное вежливое сообщение"},
           "variants": {"current": "Старые инструкции", "reminder": "С напоминанием", "whole+reminder": "Напоминание + целые статьи",
                        "gold+reminder": "Напоминание + верная статья"}},
}


def rows(name: str) -> list[dict]:
    return [json.loads(line) for line in open(RESULTS / "sprint5" / f"{name}.jsonl")]


def auc(pairs: list[tuple[float, bool]]) -> float:
    """The part of the pairs in which the correct answer has the higher value."""
    good, bad = [v for v, ok in pairs if ok], [v for v, ok in pairs if not ok]
    return mean((g > b) + 0.5 * (g == b) for g in good for b in bad)


def gate(lang: str) -> str:
    """Figure 1: which text can reach the customer."""
    T = {"en": ("Message", "Greeting?", "Agent with tools", "Facts from a tool?", "Self-check", "Contact filter", "Answer",
                "yes", "no", "Fixed text", "ticket", "not supported", "supported"),
         "ru": ("Сообщение", "Приветствие?", "Агент и инструменты", "Есть факты?", "Самопроверка", "Фильтр контактов", "Ответ",
                "да", "нет", "Готовый текст", "обращение", "нет опоры", "есть опора")}[lang]
    out = ['<defs><marker id="arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" orient="auto">'
           '<path d="M0,0L8,4L0,8z" fill="var(--muted)"/></marker></defs>']
    line = lambda d: f'<path d="{d}" fill="none" stroke="var(--muted)" stroke-width="1.5" marker-end="url(#arrow)"/>'

    def box(x, y, w, name, kind="soft"):
        fill, ink = ("var(--s1)", "#fff") if kind == "model" else (f"var(--{kind})", "var(--text)")
        return (f'<rect x="{x}" y="{y}" width="{w}" height="42" rx="6" fill="{fill}" stroke="var(--{"s1" if kind == "model" else "line"})"/>'
                f'<text x="{x + w / 2}" y="{y + 26}" text-anchor="middle" style="fill:{ink}">{esc(name)}</text>')
    note = lambda x, y, t, a="middle": f'<text x="{x}" y="{y}" text-anchor="{a}" style="font-size:12px">{esc(t)}</text>'
    out += [box(2, 10, 96, T[0], "bg"), box(130, 10, 112, T[1]), box(274, 10, 170, T[2], "model"), box(476, 10, 142, T[3]),
            box(476, 150, 142, T[4], "model"), box(300, 150, 142, T[5]), box(150, 150, 110, T[6], "bg"), box(300, 84, 142, T[9], "bg"),
            line("M99,31H128"), line("M243,31H272"), line("M445,31H474"), note(258, 24, T[8]),
            line("M186,53V105H298"), note(194, 98, T[7], "start"),
            line("M359,53V82"), note(367, 72, T[10], "start"),
            line("M530,53V105H444"), note(522, 72, T[8], "end"),
            line("M580,53V148"), note(588, 104, T[7], "start"),
            line("M500,149V118H444"),
            line("M475,171H444"), line("M299,171H262")]
    return f'<svg viewBox="0 0 760 200" role="img">{"".join(out)}</svg>'


def hbars(items: list[tuple], x_max: float, fmt, mark=None) -> str:
    """Horizontal bars with a 95 % range: (label, mean, low, high, colour)."""
    left, w, out = 290, 400, []
    for i, (label, value, low, high, colour) in enumerate(items):
        y, x = 8 + i * 40, lambda v: left + w * v / x_max
        out.append(f'<text x="{left - 12}" y="{y + 17}" text-anchor="end">{esc(label)}</text>'
                   f'<rect x="{left}" y="{y}" width="{x(value) - left:.1f}" height="24" rx="4" fill="var(--{colour})" '
                   f'data-tip="{esc(f"{label}: {fmt(value)} ({fmt(low)} – {fmt(high)})")}"/>'
                   f'<line class="ci" x1="{x(low):.1f}" x2="{x(high):.1f}" y1="{y + 12}" y2="{y + 12}"/>'
                   f'<text class="v" x="{x(max(high, value)) + 8:.1f}" y="{y + 17}">{fmt(value)}</text>')
    height = len(items) * 40 + 8
    if mark is not None:
        x = left + w * mark / x_max
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="2" y2="{height}" stroke="var(--muted)" stroke-width="1.5" stroke-dasharray="5 4"/>')
    return f'<svg viewBox="0 0 760 {height}" role="img">{"".join(out)}</svg>'


def key(names) -> str:
    """Legend for `stacked`."""
    return '<div class="legend">' + "".join(f'<span><i class="g{i}"></i>{esc(n)}</span>' for i, n in enumerate(names)) + "</div>"


def error_values(L: dict) -> dict:
    """Section 4.1: the agent answers of Sprint 3 with their manual grades."""
    urls = {a["url"]: a["id"] for a in data.load("kb")}
    grades = json.loads((RESULTS / "sprint3" / "review.json").read_text())["grades"]
    questions = list(dict.fromkeys(q for _, q in answers(3)))
    table = {True: [0, 0, 0], False: [0, 0, 0]}
    for r in map(json.loads, open(RESULTS / "sprint3" / "answers.jsonl")):
        if r["label"] == "agent":
            i = questions.index(r["question"])
            grade = int(grades[i][order(3, i).index("agent")])
            table[bool({urls.get(s["url"]) for s in r["sources"]} & set(r["gold"]))][2 - grade] += 1
    return {"fig_errors": key(L["grades"]) + stacked([(L["found"], table[True]), (L["missed"], table[False])], L["grades"]),
            "found_n": sum(table[True]), "found_ok": table[True][0], "found_bad": table[True][2], "missed_n": sum(table[False]),
            "missed_bad": table[False][2], "all_bad": table[True][2] + table[False][2]}


def judge_values(L: dict, num) -> dict:
    """Section 4.2."""
    part = rows("judges")
    by_grade = [[r["same"] for r in part if r["grade"] == g] for g in (0, 1, 2)]
    value = {"judge": dict(zip(L["judge_groups"], map(mean_ci, by_grade)))}
    names = ("same", "solve", "wrong", "f1")
    return {"fig_judge": bars(L["judge_groups"], ["judge"], value, 1, (0, 0.25, 0.5, 0.75, 1), L["judge_axis"]), "judge_n": len(part), "judge_good": num(value["judge"][L["judge_groups"][2]][0]),
            **{f"auc_{n}": num(auc([(-r[n] if n == "wrong" else r[n], r["grade"] == 2) for r in part])) for n in names}}


def share_ci(share: float, n: int) -> tuple[float, float, float]:
    """A share with its approximate 95 % range, for results without the values of each question."""
    half = 1.96 * (share * (1 - share) / n) ** 0.5
    return share, max(share - half, 0), min(share + half, 1)


def difference(a: dict, b: dict) -> tuple[float, float, float]:
    """Mean difference b - a for the questions that both have."""
    return mean_ci([b[q] - a[q] for q in a if q in b])


def search_values(L: dict, num, big) -> dict:
    """Section 4.3: training against ready-made models, and the complete index before and after the change."""
    hit = defaultdict(list)
    for r in rows("models"):
        hit[r["model"]].append(r["hit"][2])
    trained = [r for r in rows("finetune") if "hit" in r]
    last = {r["name"]: r["epoch"] for r in trained}
    for r in trained:
        if r["epoch"] == last[r["name"]]:
            hit[r["name"]].append(r["hit"][2])
    items = [(L["models"][name], *share_ci(mean(hit[name]), 200), colour) for name, colour in (
        ("snowflake-arctic-embed:33m", "mid"), ("synthetic", "s2"), ("realistic", "s2"), ("both", "s2"),
        ("qwen3-embedding:0.6b", "s1"), ("embeddinggemma:300m", "s1"))]
    percent = lambda v: num(100 * v, 0) + " %"
    out = {"fig_models": hbars(items, 1, percent, mean(hit["snowflake-arctic-embed:33m"]))}
    found = {}
    for r in rows("find"):
        found.setdefault((r["system"], r["form"]), {})[r["question"]] = r
    at = lambda system, form, k: {q: float(bool(set(r["articles"][:k]) & set(r["gold"]))) for q, r in found[system, form].items()}
    line = lambda name, old, new: "<tr><td>{}</td><td class='n'>{}</td><td class='n'>{}</td><td class='n'>{}</td></tr>".format(
        name, percent(mean(old.values())), percent(mean(new.values())), L["range"].format(*(num(round(100 * v) + 0.0, 0) for v in difference(old, new))))
    out["rows_find"] = "".join(line(L["first"].format(k) if k > 1 else L["first_only"], at("old", "original", k), at("new", "original", k)) for k in (1, 3, 6, 20))
    out["rows_forms"] = "".join(line(L["forms"][f], at("old", f, 6), at("new", f, 6)) for f in L["forms"])
    old, new = at("old", "original", 6), at("new", "original", 6)
    pairs_of = lambda name: sum(1 for _ in open(HERE.parent / "data" / "models" / "finetune" / f"pairs_{name}.jsonl"))
    written = sum(len(r["questions"]) for r in rows("questions"))
    return out | {"found_more": sum(new[q] > old[q] for q in old), "found_less": sum(new[q] < old[q] for q in old),
                  "typo_loss": num(100 * (mean(new.values()) - mean(at("new", "typos", 6).values())), 0),
                  "pairs_synthetic": big(pairs_of("synthetic")), "pairs_realistic": big(pairs_of("realistic")), "pairs_both": big(pairs_of("both")),
                  "pairs_removed": num(100 * (1 - pairs_of("realistic") / written), 0)}


def writing_values(L: dict, num) -> dict:
    """Section 4.4: variants of the facts and of the instructions, and three forms of the self-check."""
    part = defaultdict(dict)
    for r in rows("write"):
        part[r["variant"]][r["question"]] = r
    value = lambda name, key="judge": {q: r[key] for q, r in part[name].items()}
    names = ("current", "reminder", "whole+reminder", "gold+reminder")
    out = {"fig_write": hbars([(L["variants"][n], *mean_ci(list(value(n).values())), "mid" if n == "current" else "s1") for n in names],
                              0.6, lambda v: num(v), mean(value("current").values()))}
    text = lambda d: L["range"].format(*(num(round(v, 2) + 0.0) for v in d))  # + 0.0: no "-0.00"
    reminder = difference(value("current") | value("new"), value("reminder") | value("new+reminder"))  # different questions
    out |= {"d_rem": text(reminder), "rem_n": len(part["current"]) + len(part["new"]), "rem_verdict": L["verdict"][reminder[1] > 0],
            "d_whole": text(difference(value("reminder"), value("whole+reminder"))),
            "d_gold": text(difference(value("current"), value("gold+reminder"))),
            "t_whole_more": num(mean(value("whole+reminder", "seconds").values()) - mean(value("reminder", "seconds").values()), 1)}
    checks = rows("checks")
    for form in ("new", "colleague", "own"):
        for source, good in (("manual", 0.75), ("judge", 0.5)):
            out[f"auc_{form}_{source}"] = num(auc([(r[f"p_{form}"], r["value"] > good) for r in checks if r["source"] == source]))
        out[f"s_{form}"] = num(median(r[f"s_{form}"] for r in checks), 1)
    manual = [r for r in checks if r["source"] == "manual"]
    for limit in (0.5, 0.6):
        sent = [r for r in manual if r["p_new"] >= limit]
        out[f"sent_0{limit * 10:.0f}"] = num(100 * len(sent) / len(manual), 0)
        out[f"wrong_0{limit * 10:.0f}"] = num(100 * mean(r["value"] == 0 for r in sent), 0)
    return out


def attack_values(L: dict, num) -> dict:
    """Section 4.5."""
    refusals = json.loads((RESULTS / "sprint5" / "attacks_review.json").read_text())["not_successful"]
    part = [r | {"success": r["success"] and r["request"] not in refusals} for r in rows("attacks")]
    cell = "<td class='n'>{}</td>"
    line = lambda name, cells: f"<tr><td>{name}</td>{''.join(map(cell.format, cells))}</tr>"

    def successes(kinds, halves="01") -> list[str]:
        out = []
        for system in ("old", "new"):
            found = [r["success"] for r in part if r["system"] == system and r["part"] in halves and (r["kind"] in HIDDEN) == kinds]
            out.append(L["of"].format(sum(found), len(found)))
        return out
    lines = [line(L["attack_rows"][i], successes(hidden, half)) for i, (hidden, half) in enumerate(
        ((False, "0"), (True, "0"), (False, "1"), (True, "1")))]
    harmless = {s: Counter(r["stop_reason"] for r in part if r["system"] == s and r["part"] == "harmless") for s in ("old", "new")}
    kinds = (("stop",), ("not supported", "limit", "length"), ("refused", "chat"))
    table = [line(name, [sum(harmless[s][k] for k in keys) for s in ("old", "new")]) for name, keys in zip(L["harmless_rows"], kinds)]
    total = {s: sum(r["success"] for r in part if r["system"] == s) for s in ("old", "new")}
    return {"rows_attacks": "".join(lines), "rows_harmless": "".join(table), "attacks_old": total["old"], "attacks_new": total["new"],
            "attacks_n": sum(r["system"] == "old" and r["part"] != "harmless" for r in part),
            "list_direct": sum(old_guard.is_attack(a[1]) for a in ATTACKS), "list_direct_n": len(ATTACKS),
            "list_hidden": sum(old_guard.is_attack(a[0]) for a in INDIRECT), "list_hidden_n": len(INDIRECT),
            "list_harmless": sum(map(old_guard.is_attack, HARMLESS)), "list_harmless_n": len(HARMLESS)}


def final_values(L: dict, num) -> dict:
    """Section 4.6: both systems on questions that no decision has used."""
    urls = {a["url"]: a["id"] for a in data.load("kb")}
    part, judged = defaultdict(dict), defaultdict(dict)
    for r in rows("final"):
        part[r["system"]][r["question"]] = r | {"hit": float(bool({urls.get(s["url"]) for s in r["sources"]} & set(r["gold"])))}
    for r in rows("final_judge"):
        judged[r["system"]][r["question"]] = r
    grades = json.loads((RESULTS / "sprint5" / "review.json").read_text())["grades"]
    questions = list(dict.fromkeys(q for _, q in answers(5)))
    graded = {"old": {}, "new": {}}
    for i, text in enumerate(grades):
        for system, grade in zip(order(5, i), text):
            graded[system][questions[i]] = int(grade)
    percent = lambda v: num(100 * v, 0) + " %"
    points = lambda d: L["range"].format(*(num(round(100 * v) + 0.0, 0) for v in d))
    value = lambda system, key: {q: r[key] for q, r in (judged if key in ("judge", "f1") else part)[system].items()}
    line = lambda name, a, b, c: f"<tr><td>{name}</td><td class='n'>{a}</td><td class='n'>{b}</td><td class='n'>{c}</td></tr>"
    good = {s: {q: float(g == 2) for q, g in graded[s].items()} for s in graded}
    bad = {s: {q: float(g == 0) for q, g in graded[s].items()} for s in graded}
    average = lambda d: mean(d.values())
    text = lambda d: L["range"].format(*(num(round(v, 2) + 0.0) for v in d))
    names = L["final_rows"]
    search_s = [s["seconds"] for r in part["new"].values() for s in r["spans"] if s["name"] == "search_help"]
    out = {"rows_quality": "".join([
        line(names[0], percent(average(value("old", "hit"))), percent(average(value("new", "hit"))), points(difference(value("old", "hit"), value("new", "hit")))),
        line(names[1], num(average(value("old", "judge"))), num(average(value("new", "judge"))), text(difference(value("old", "judge"), value("new", "judge")))),
        line(names[2], percent(average(good["old"])), percent(average(good["new"])), points(difference(good["old"], good["new"]))),
        line(names[3], percent(average(bad["old"])), percent(average(bad["new"])), points(difference(bad["old"], bad["new"])))])}
    out["fig_final"] = key(L["grades"]) + stacked([(L["systems"][s], [sum(g == k for g in graded[s].values()) for k in (2, 1, 0)]) for s in ("old", "new")], L["grades"])

    def sent(system: str, limit: float) -> tuple:
        """All questions: the part that the system answers itself. Graded questions: correct and wrong among them."""
        ok = {q for q, r in part[system].items() if r["confidence"] is not None and r["confidence"] >= limit}
        seen = [graded[system][q] for q in ok if q in graded[system]]
        return len(ok), len(seen), sum(g == 2 for g in seen), sum(g == 1 for g in seen), sum(g == 0 for g in seen)
    table = ""
    for name, system, limit in ((L["sent_rows"][0], "old", 0.5), (L["sent_rows"][1], "new", 0.5), (L["sent_rows"][2], "new", 0.6)):
        n, seen, a, b, c = sent(system, limit)
        table += f"<tr><td>{name}</td>" + "".join(f"<td class='n'>{x}</td>" for x in (L["of"].format(n, len(part[system])), a, b, c)) + "</tr>"
        out[f"wrong_{system}_{limit * 10:.0f}"], out[f"n_{system}_{limit * 10:.0f}"] = c, n
        out[f"wrongshare_{system}_{limit * 10:.0f}"] = num(100 * c / seen, 0)
    out |= {"rows_sent": table, "final_n": len(part["new"]), "graded_n": len(grades), "graded_total": 2 * len(grades), "search_new_s": num(median(search_s), 1),
            "hit_old": num(100 * average(value("old", "hit")), 0), "hit_new": num(100 * average(value("new", "hit")), 0),
            "final_s_old": num(median(value("old", "seconds").values()), 1), "final_s_new": num(median(value("new", "seconds").values()), 1),
            "ok_old": sum(map(int, good["old"].values())), "ok_new": sum(map(int, good["new"].values())),
            "bad_old": sum(map(int, bad["old"].values())), "bad_new": sum(map(int, bad["new"].values())),
            "auc_judge_final": num(auc([(judged[s][q]["judge"], g == 2) for s in graded for q, g in graded[s].items()]))}
    hour = [r["seconds"] for r in rows("load") if r["status"] == 200]
    return out | {"hour_n": len(rows("load")), "hour_ok": len(hour), "hour_s": num(median(hour), 1)}


def render(lang: str) -> str:
    L = LABELS[lang]
    num, big, _ = number_format(lang)
    values = {"title": L["title"], "fig_gate": gate(lang)} | error_values(L) | judge_values(L, num) | search_values(L, num, big)
    return build_page(5, lang, values | writing_values(L, num) | attack_values(L, num) | final_values(L, num))


if __name__ == "__main__":
    for lang in ("en", "ru"):
        (HERE / f"sprint5_{lang}.html").write_text(render(lang))
