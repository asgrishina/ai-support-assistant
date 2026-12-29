"""Build the Sprint 2 reports (English and Russian) from the measured results.

Usage: uv run python reports/build_sprint2.py
"""

import json
import sys
from pathlib import Path
from statistics import mean, median

from common import build_page, esc, legend, lines, number_format, stacked
from support_assistant import data
from support_assistant.metrics import mean_ci, search_metrics, token_f1

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "experiments"))
from blind_review import VARIANTS, answers, order  # noqa: E402

RESULTS = HERE.parent / "results" / "sprint2"
FULL = "full_snowflake-arctic-embed_160"
LABELS = {
    "en": {"title": "Sprint 2: RAG", "points": " points", "bm25": "Keywords (BM25)", "dense": "Embeddings", "hybrid": "Hybrid (RRF)",
           "hybrid+rerank10": "Hybrid + reranker (10)", "dense+rerank20": "Embeddings + reranker (20)",
           "exact": "exact", "hit": "Questions with a correct article in the first k, %", "k": "k, number of articles",
           "domain": "Domains", "booking": "Bookings", "refund": "Refunds",
           "grades": ("Correct", "Partly correct", "Wrong or invented"),
           "rag3": "RAG, 3 chunks", "rag5": "RAG, 5 chunks", "correct article": "Correct article given",
           "found": "Found", "missed": "Missed", "short": {"rag3": "RAG", "correct article": "article given"}},
    "ru": {"title": "Спринт 2: RAG", "points": " пункта", "bm25": "Ключевые слова (BM25)", "dense": "Эмбеддинги", "hybrid": "Гибрид (RRF)",
           "hybrid+rerank10": "Гибрид + реранкер (10)", "dense+rerank20": "Эмбеддинги + реранкер (20)",
           "exact": "точный", "hit": "Вопросы с верной статьёй среди первых k, %", "k": "k, число статей",
           "domain": "Домены", "booking": "Бронирования", "refund": "Возвраты",
           "grades": ("Верно", "Частично верно", "Неверно или выдумано"),
           "rag3": "RAG, 3 фрагмента", "rag5": "RAG, 5 фрагментов", "correct article": "Дана верная статья",
           "found": "Найдена", "missed": "Не найдена", "short": {"rag3": "RAG", "correct article": "дана статья"}},
}


def rows(name: str) -> list[dict]:
    return [json.loads(line) for line in open(RESULTS / f"{name}.jsonl")]


def search_table(ks=(1, 3, 5, 10)) -> dict:
    """{config: {measure: (mean, low, high)}} over all 200 questions, and for each question set."""
    out = {}
    for r in rows("search"):
        for part in ("all", r["set"]):
            cell = out.setdefault((r["config"], part), {})
            for k in ks:
                m = search_metrics(r["ranked"], r["gold"], k)
                cell.setdefault(f"hit{k}", []).append(m["hit"])
                cell.setdefault(f"recall{k}", []).append(m["recall"])
            cell.setdefault("mrr", []).append(m["rr"])
    return out


def pipeline(lang: str) -> str:
    """Figure 1: the two phases, drawn on a grid of 5 columns."""
    T = {"en": ("One time", "For each question", ["Help articles", "Clean and cut", "Embedding model", "Vector database"],
                ["Question", "Embedding model", "Search: best k", "LLM writes answer"]),
         "ru": ("Один раз", "Для каждого вопроса", ["Статьи справки", "Очистка, нарезка", "Модель эмбеддингов", "Векторная база"],
                ["Вопрос", "Модель эмбеддингов", "Поиск: лучшие k", "LLM пишет ответ"])}[lang]
    x = lambda col: 2 + col * 156
    out = ['<defs><marker id="arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" orient="auto">'
           '<path d="M0,0L8,4L0,8z" fill="var(--muted)"/></marker></defs>']
    arrow = lambda x1, y1, x2, y2: (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="var(--muted)" '
                                    'stroke-width="1.5" marker-end="url(#arrow)"/>')
    for title, names, first, y in ((T[0], T[2], 0, 26), (T[1], T[3], 1, 126)):
        out.append(f'<text class="v" x="{x(first)}" y="{y - 10}">{esc(title)}</text>')
        for i, name in enumerate(names):
            col = first + i
            shared = col == 2
            out.append(f'<rect x="{x(col)}" y="{y}" width="132" height="44" rx="6" '
                       f'fill="var(--{"s1" if shared else "soft"})" stroke="var(--{"s1" if shared else "line"})"/>'
                       f'<text x="{x(col) + 66}" y="{y + 27}" text-anchor="middle" '
                       f'style="fill:{"#fff" if shared else "var(--text)"}">{esc(name)}</text>')
            if i:
                out.append(arrow(x(col) - 23, y + 22, x(col) - 2, y + 22))
    out.append(arrow(x(3) + 66, 71, x(3) + 66, 124))
    return f'<svg viewBox="0 0 760 176" role="img">{"".join(out)}</svg>'


def topic_map(L: dict) -> str:
    """Figure 2: chunks of three topics and two questions on the two main directions."""
    points = json.loads((RESULTS / "map.json").read_text())
    xs, ys = zip(*(p["xy"] for p in points))
    px = lambda x: 20 + 700 * (x - min(xs)) / (max(xs) - min(xs))
    py = lambda y: 330 - 300 * (y - min(ys)) / (max(ys) - min(ys))
    topics = ("domain", "booking", "refund")
    out = [f'<circle class="f{topics.index(p["topic"]) + 1}" cx="{px(p["xy"][0]):.1f}" cy="{py(p["xy"][1]):.1f}" r="5" '
           f'data-tip="{esc(p["text"])}"/>' for p in points if p["topic"] in topics]
    for p in points:
        if p["topic"] == "question":
            x, y = px(p["xy"][0]), py(p["xy"][1])
            left = x > 420
            out.append(f'<path d="M{x:.1f},{y - 9:.1f}l9,9l-9,9l-9,-9z" fill="var(--text)" stroke="var(--bg)" stroke-width="2" '
                       f'data-tip="{esc(p["text"])}"/>'
                       f'<text class="v" x="{x + (-14 if left else 14):.1f}" y="{y + 4:.1f}" text-anchor="{"end" if left else "start"}" '
                       f'style="paint-order:stroke;stroke:var(--bg);stroke-width:4px">{esc(p["text"])}</text>')
    return legend([L[t] for t in topics]) + f'<svg viewBox="0 0 760 350" role="img">{"".join(out)}</svg>'


def html_rows(table: list[list]) -> str:
    return "".join("<tr>" + "".join(f'<td{" class=n" if i else ""}>{c}</td>' for i, c in enumerate(r)) + "</tr>" for r in table)


def answer_values(L: dict, num, ci) -> dict:
    """Values for the sections about the complete answers."""
    review = lambda sprint: json.loads((RESULTS.parent / f"sprint{sprint}" / "review.json").read_text())["grades"]
    grade = {v: [int(g[order(2, i).index(v)]) for i, g in enumerate(review(2))] for v in VARIANTS[2]}
    first = {mode: [int(g[order(1, i).index(("qwen2.5:1.5b", mode))]) for i, g in enumerate(review(1))] for mode in ("gold", "none")}
    grade["none"] = first["none"]
    ref = {q["question"]: q["answer"] for q in data.split("simulated")[0]}
    texts = answers(2)
    context = [r for r in map(json.loads, open(RESULTS.parent / "sprint1" / "context.jsonl")) if r["key"]["model"] == "qwen2.5:1.5b"]
    texts |= {("none", r["key"]["question"]): r["text"] for r in context if r["key"]["mode"] == "none"}
    f1 = {v: [token_f1(t, ref[q]) for (w, q), t in texts.items() if w == v] for v in grade}
    # found = a correct article was in the prompt with 3 chunks. The rows have the same order as the grades.
    url = {a["id"]: a["url"] for a in data.load("kb")}
    found = [bool({url[i] for i in r["gold"]} & {s["url"] for s in r["sources"]}) for r in rows("answers") if r["label"] == "rag3"]

    count = lambda g: [g.count(x) for x in (2, 1, 0)]
    head = "<div class='legend'>" + "".join(f"<span><i class='g{i}'></i>{esc(n)}</span>" for i, n in enumerate(L["grades"])) + "</div>"
    diff = lambda a, b: ci(mean_ci([x - y for x, y in zip(a, b)]))
    out = {"fig_review": head + stacked([(L[v], count(grade[v])) for v in ("correct article", "rag3", "rag5")], L["grades"]),
           "diff_rag3_given": diff(grade["rag3"], grade["correct article"]), "diff_rag5_rag3": diff(grade["rag5"], grade["rag3"]),
           "diff_rag3_none": diff(grade["rag3"], grade["none"]),
           "cut_given": sum(r["key"]["mode"] == "gold" and r["output_tokens"] >= 160 for r in context),
           "time_rag3": num(median(r["seconds"] for r in rows("answers") if r["label"] == "rag3"), 1),
           "same_grade": sum(a == b for a, b in zip(first["gold"], grade["correct article"]))}
    for v, name in (("rag3", "rag3"), ("rag5", "rag5"), ("correct article", "given"), ("none", "none")):
        out[f"f1_{name}"] = ci(mean_ci(f1[v]))
        out[f"ok_{name}"], _, out[f"bad_{name}"] = count(grade[v])
        out[f"okp_{name}"] = num(100 * grade[v].count(2) / len(found), 0)
    for k, part in json.loads((RESULTS / "wait.json").read_text()).items():
        out[f"wait_{k}"] = num(median(seconds for _, seconds in part), 1)
    bars = []
    for name, state in (("found", True), ("missed", False)):
        part = {v: [g for g, f in zip(grade[v], found) if f == state] for v in ("rag3", "correct article")}
        out[f"n_{name}"], out[f"diff_{name}"] = found.count(state), diff(part["rag3"], part["correct article"])
        for v, short in (("rag3", "rag3"), ("correct article", "given")):
            bars.append((f"{L[name]} ({found.count(state)}): {L['short'][v]}", count(part[v])))
            out[f"ok_{name}_{short}"], _, out[f"bad_{name}_{short}"] = count(part[v])
    return out | {"fig_cause": head + stacked(bars, L["grades"])}


def render(lang: str) -> str:
    L = LABELS[lang]
    num, big, ci = number_format(lang)
    T = search_table()
    index = {r["name"]: r for r in rows("index")}
    ann = json.loads((RESULTS / "ann.json").read_text())
    pct = lambda config, m, part="all": num(100 * mean(T[config, part][m]), 1)
    points = lambda a, b: ci([100 * x for x in mean_ci([x - y for x, y in zip(a, b)])], 1) + L["points"]
    diff = lambda a, b, m: points(T[a, "all"][m], T[b, "all"][m])
    seconds = {}
    for r in rows("search"):
        seconds.setdefault(r["config"], []).append(r["seconds"])
    # The saved time of a reranker does not include the search before it.
    base = lambda config: 0 if "+rerank" not in config else median(seconds[config.split("+")[0]])
    ms = lambda config: num(1000 * (median(seconds[config]) + base(config)), 0)

    pool = lambda model, size: f"pool_{model}_{size}"
    models = [("all-minilm", 384, 256), ("snowflake-arctic-embed", 384, 512), ("nomic-embed-text", 768, big(2048))]
    row_measures = lambda c: [pct(c, "hit3"), pct(c, "hit10"), num(mean(T[c, "all"]["mrr"]))]
    modes = ("bm25", "dense", "hybrid", "dense+rerank20", "hybrid+rerank10")

    values = {
        "title": L["title"], "kb_n": big(6221), "pipeline": pipeline(lang), "fig_map": topic_map(L),
        "chunks": big(index[FULL]["chunks"]), "index_min": num(index[FULL]["seconds"] / 60, 0),
        "pool_n": big(index[pool("all-minilm", 160)]["articles"]),
        "rows_models": html_rows([[m, dim, limit, num(index[pool(m, 160)]["seconds"], 0)] + row_measures(pool(m, 160) + "|dense")
                                  for m, dim, limit in models]),
        "rows_sizes": html_rows([[s, big(index[pool("snowflake-arctic-embed", s)]["chunks"])]
                                 + row_measures(pool("snowflake-arctic-embed", s) + "|dense") for s in (80, 160, 320)]),
        "rows_modes": html_rows([[L[m], pct(f"{FULL}|{m}", "hit1"), pct(f"{FULL}|{m}", "hit3"), pct(f"{FULL}|{m}", "hit5"),
                                  pct(f"{FULL}|{m}", "hit10"), num(mean(T[f"{FULL}|{m}", "all"]["mrr"])), ms(f"{FULL}|{m}")] for m in modes]),
        "rows_ann": html_rows([[L.get(r["ef"], r["ef"]), num(100 * r["recall"], 1), num(r["ms"], 1)] for r in ann[:-1]]),
        "fig_modes": legend([L["bm25"], L["dense"], L["hybrid+rerank10"]]) + lines(
            (1, 3, 5, 10), {L[m]: [100 * mean(T[f"{FULL}|{m}", "all"][f"hit{k}"]) for k in (1, 3, 5, 10)]
                            for m in ("bm25", "dense", "hybrid+rerank10")}, 100, (0, 25, 50, 75, 100), L["k"], L["hit"]),
        "diff_dense_bm25": diff(f"{FULL}|dense", f"{FULL}|bm25", "hit3"),
        "diff_hybrid_dense": diff(f"{FULL}|hybrid", f"{FULL}|dense", "hit3"),
        "diff_best_dense": diff(f"{FULL}|hybrid+rerank10", f"{FULL}|dense", "hit3"),
        "pool_hit3": pct(pool("snowflake-arctic-embed", 160) + "|dense", "hit3"), "full_hit3": pct(f"{FULL}|dense", "hit3"),
        "expert_hit3": pct(f"{FULL}|dense", "hit3", "expert"), "simulated_hit3": pct(f"{FULL}|dense", "hit3", "simulated"),
        "bm25_hit3": pct(f"{FULL}|bm25", "hit3"),
        "types_hit3": pct(f"{FULL}_articles_only|dense", "hit3"),
    }
    confirm = rows("confirm")
    for name, sets in (("dev", ("simulated", "expert")), ("syn", ("synthetic",))):
        g = {c: [float(r["in3"]) for r in confirm if r["config"] == c and r["set"] in sets] for c in ("dense", "hybrid+rerank10")}
        values[f"in3_{name}_dense"], values[f"in3_{name}_best"] = (num(100 * mean(v), 1) for v in g.values())
        values[f"in3_{name}_diff"] = points(g["hybrid+rerank10"], g["dense"])
    kind = {a["id"]: a["article_type"] for a in data.load("kb")}
    top3 = [kind[i] for r in rows("search") if r["config"] == f"{FULL}|dense" for i in r["ranked"][:3]]
    values["request_share"] = num(100 * mean(t == "feature_request" for t in top3), 0)
    return build_page(2, lang, values | answer_values(L, num, ci))


if __name__ == "__main__":
    for lang in ("en", "ru"):
        (HERE / f"sprint2_{lang}.html").write_text(render(lang))
