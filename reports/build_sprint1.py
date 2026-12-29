"""Build the Sprint 1 reports (English and Russian) from the measured results.

Usage: uv run python reports/build_sprint1.py
"""

import json
import sys
from itertools import combinations
from pathlib import Path
from statistics import mean, median

from common import bars, build_page, esc, legend, number_format, scatter, slope, stacked
from support_assistant import data
from support_assistant.llm import PRICES
from support_assistant.metrics import mean_ci, token_f1

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "experiments"))
from blind_review import VARIANTS, order  # noqa: E402

RESULTS = HERE.parent / "results" / "sprint1"
SMALL, LARGE = "qwen2.5:0.5b", "qwen2.5:1.5b"
MODES = ("none", "gold", "gold+4")

LABELS = {
    "en": {"none": "No article", "gold": "Correct article", "gold+4": "Correct + 4 wrong", "f1": "Token F1",
           "floor": "Wrong-answer floor",
           "temp": "Temperature", "quality": "Quality (token F1)", "same": "Agreement between 3 runs", "users": "Requests at the same time",
           "lat": "Median answer time, s", "ptok": "Prompt length, tokens", "ttft": "Time to first token, s",
           "title": "Sprint 1: LLM service", "ref": "Reference", "grades": ("Correct", "Partly correct", "Wrong or invented")},
    "ru": {"none": "Без статьи", "gold": "Верная статья", "gold+4": "Верная + 4 лишние", "f1": "Token F1",
           "floor": "Уровень чужого ответа",
           "temp": "Температура", "quality": "Качество (token F1)", "same": "Совпадение 3 запусков", "users": "Одновременные запросы",
           "lat": "Медиана времени ответа, с", "ptok": "Длина промпта, токены", "ttft": "Время до первого токена, с",
           "title": "Спринт 1: LLM-сервис", "ref": "Эталон", "grades": ("Верно", "Частично верно", "Неверно или выдумано")},
}


def rows(name: str) -> list[dict]:
    return [r | r.pop("key") for r in map(json.loads, open(RESULTS / f"{name}.jsonl"))]


def analyse() -> dict:
    """All values that the text and the figures use."""
    dev, _ = data.split("simulated")
    ref = {q["question"]: q["answer"] for q in dev}
    ctx, tmp, ndl, ndl1 = rows("context"), rows("temperature"), rows("needle5"), rows("needle")
    for r in ctx + tmp:
        r["f1"] = token_f1(r["text"], ref[r["question"]])
    cell = {(m, k): [r for r in ctx if r["model"] == m and r["mode"] == k] for m in (SMALL, LARGE) for k in MODES}
    asked = [r["question"] for r in cell[LARGE, "gold"]]
    kb = {a["id"]: a["contents"] for a in data.load("kb")}
    lead = [token_f1(" ".join(" ".join(kb[i] for i in q["article_ids"]).split()[:60]), q["answer"])
            for q in dev if q["question"] in asked]
    a = {
        "tokens": json.loads((RESULTS / "tokens.json").read_text()),
        "load": json.loads((RESULTS / "load.json").read_text()),
        "n": len(asked), "ref": ref, "cell": cell,
        "f1": {k: mean_ci([r["f1"] for r in v]) for k, v in cell.items()},
        "floor": mean(token_f1(ref[p], ref[q]) for p in asked for q in asked if p != q),
        "lead": mean_ci(lead),
        "time": {k: median(r["total_s"] for r in v) for k, v in cell.items()},
        "cut": {k: sum(r["stop_reason"] == "length" for r in v) for k, v in cell.items()},
        "speed": {m: median(r["output_tokens"] / (r["total_s"] - r["ttft_s"]) for r in cell[m, "gold"]) for m in (SMALL, LARGE)},
        "tok_in": mean(r["input_tokens"] for r in cell[LARGE, "gold"]),
        "tok_out": mean(r["output_tokens"] for r in cell[LARGE, "gold"]),
        "ttft_pts": {m: [(r["input_tokens"], r["ttft_s"]) for k in MODES for r in cell[m, k]] for m in (SMALL, LARGE)},
    }
    pair = lambda x, y: mean_ci([p["f1"] - q["f1"] for p, q in zip(cell[x], cell[y])])
    a["diff"] = {"small_gold": pair((SMALL, "gold"), (SMALL, "none")), "large_gold": pair((LARGE, "gold"), (LARGE, "none")),
                 "small_noise": pair((SMALL, "gold+4"), (SMALL, "gold")), "large_noise": pair((LARGE, "gold+4"), (LARGE, "gold")),
                 "model": pair((LARGE, "gold"), (SMALL, "gold")), "model_noise": pair((LARGE, "gold+4"), (SMALL, "gold+4"))}
    grades = json.loads((RESULTS / "review.json").read_text())["grades"]
    a["review"] = {v: [int(g[order(1, i).index(v)]) for i, g in enumerate(grades)] for v in VARIANTS[1]}
    a["diff"] |= {"rev_model": mean_ci([x - y for x, y in zip(a["review"][LARGE, "gold"], a["review"][SMALL, "gold"])]),
                  "rev_article": mean_ci([x - y for x, y in zip(a["review"][LARGE, "gold"], a["review"][LARGE, "none"])])}
    graded = [(g, r["f1"]) for v in VARIANTS[1] for g, r in zip(a["review"][v], cell[v])]
    a["f1_wrong_max"] = max(f for g, f in graded if g == 0)
    a["f1_right_min"] = min(f for g, f in graded if g == 2)
    a["needle"] = {m: [100 * mean(r["code"] in r["text"] for r in ndl if r["model"] == m and r["depth"] == d)
                       for d in (0, 25, 50, 75, 100)] for m in (SMALL, LARGE)}
    a["needle1"] = {m: 100 * mean(r["code"] in r["text"] for r in ndl1 if r["model"] == m) for m in (SMALL, LARGE)}
    a["temp"] = {}
    for t in (0.0, 0.7, 1.3):
        sub = [r for r in tmp if r["temperature"] == t]
        by_q = [[r["text"] for r in sub if r["question"] == q] for q in sorted({r["question"] for r in sub})]
        a["temp"][t] = (mean_ci([mean(r["f1"] for r in sub if r["question"] == q) for q in sorted({r["question"] for r in sub})]),
                        mean_ci([mean(token_f1(x, y) for x, y in combinations(ts, 2)) for ts in by_q]))
        if t == 0:
            a["same_0"] = sum(len(set(ts)) == 1 for ts in by_q)
            a["n_temp"] = len(by_q)
    return a


def phases(lang) -> str:
    """Animated diagram for Figure 2: prompt tokens light up together, answer tokens one by one."""
    words = {"en": ("Prefill: reads all tokens together", "Decode: writes one token at a time"),
             "ru": ("Prefill: читает все токены вместе", "Decode: пишет по одному токену")}[lang]
    box = lambda x, cls, begin: (f'<rect x="{x}" y="34" width="36" height="28" rx="4" fill="var(--line)"/>'
                                 f'<rect class="{cls}" x="{x}" y="34" width="36" height="28" rx="4">'
                                 f'<animate attributeName="opacity" dur="7s" repeatCount="indefinite" calcMode="discrete" '
                                 f'values="0;1;1" keyTimes="0;{begin:.2f};1"/></rect>')
    out = [f'<text x="10" y="20">{words[0]}</text><text x="350" y="20">{words[1]}</text>']
    out += [box(10 + 40 * i, "f1", 0.12) for i in range(8)]
    out += [box(350 + 40 * i, "f2", 0.22 + 0.07 * i) for i in range(10)]
    return f'<svg viewBox="0 0 760 72" role="img">{"".join(out)}</svg>'


def render(lang: str, a: dict) -> str:
    L = LABELS[lang]
    t = a["tokens"]
    num, big, ci = number_format(lang)
    (en, en_tok), (ru, ru_tok) = t["examples"].items()
    chips = lambda toks: "".join(f'<span class="token">{esc(x)}</span>' for x in toks)
    models = (SMALL, LARGE)
    modes = [L[m] for m in MODES]

    dashes = f'<span><i style="height:0;border-top:2px dashed var(--muted);border-radius:0;vertical-align:4px"></i>{L["floor"]}, {num(a["floor"])}</span></div>'
    fig_context = legend(models).replace("</div>", dashes) + bars(
        modes, models, {m: {L[k]: a["f1"][m, k] for k in MODES} for m in models},
        0.6, (0, 0.2, 0.4, 0.6), L["f1"], floor=(L["floor"], a["floor"]))
    review_rows = [(f"{m}, {L[k].lower()}", [a["review"][m, k].count(g) for g in (2, 1, 0)])
                   for m, k in ((LARGE, "none"), (SMALL, "gold"), (LARGE, "gold"))]
    fig_review = "<div class='legend'>" + "".join(
        f"<span><i class='g{i}'></i>{esc(n)}</span>" for i, n in enumerate(L["grades"])) + "</div>" + stacked(review_rows, L["grades"])
    temps = [str(x) for x in a["temp"]]
    fig_temp = legend([L["quality"], L["same"]]) + bars(
        [f'T = {x}' for x in temps], [L["quality"], L["same"]],
        {L["quality"]: {f"T = {x}": v[0] for x, v in a["temp"].items()},
         L["same"]: {f"T = {x}": v[1] for x, v in a["temp"].items()}}, 1, (0, 0.25, 0.5, 0.75, 1), L["f1"])
    fig_ttft = legend(models) + scatter(a["ttft_pts"], 6000, (0, 1000, 2000, 3000, 4000, 5000, 6000), 12, (0, 3, 6, 9, 12), L["ptok"], L["ttft"])
    lat = {r["users"]: median(r["total_s"]) for r in a["load"]}
    fig_load = bars([str(u) for u in lat], [L["lat"]], {L["lat"]: {str(u): (v,) for u, v in lat.items()}},
                    20, (0, 5, 10, 15, 20), L["lat"], fmt="{:.1f}", x_label=L["users"])

    values = {
        "title": L["title"],
        "kb_n": big(t["kb_articles"]), "kb_median": t["kb_median"], "kb_max": big(t["kb_max"]),
        "kb_tokens": num(t["kb_total"] / 1e6), "kb_cost": num(t["kb_total"] * 4e-6, 0),
        "tokens_en": chips(en_tok), "tokens_ru": chips(ru_tok), "ntok_en": len(en_tok), "ntok_ru": len(ru_tok),
        "probs": f"<div class='prob' id='probs' data-logprobs='{esc(json.dumps(t['next_token']))}'>" + "".join(
            f"<span>{esc(w.strip())}</span><div></div><span></span>" for w, _ in t["next_token"]) + "</div>",
        "phases_en": phases("en"), "phases_ru": phases("ru"),
        "n": a["n"], "fit": num(100 * t["gold_fit_share_dev"], 0), "floor": num(a["floor"]), "lead": ci(a["lead"]),
        "fig_context": fig_context, "fig_review": fig_review, "fig_temp": fig_temp, "fig_ttft": fig_ttft, "fig_load": fig_load,
    }
    for name, m in (("small", SMALL), ("large", LARGE)):
        for key, mode in (("none", "none"), ("gold", "gold"), ("noise", "gold+4")):
            values[f"f1_{name}_{key}"] = ci(a["f1"][m, mode])
            values[f"time_{name}_{key}"] = num(a["time"][m, mode], 1)
            values[f"cut_{name}_{key}"] = a["cut"][m, mode]
        values[f"speed_{name}"] = num(a["speed"][m], 0)
        values[f"needle_{name}"] = num(mean(a["needle"][m]), 0)
        values[f"needle1_{name}"] = num(a["needle1"][m], 0)
        for g in (0, 1, 2):
            values[f"rev{g}_{name}"] = a["review"][m, "gold"].count(g)
        values[f"revp_{name}"] = num(100 * a["review"][m, "gold"].count(2) / a["n"], 0)
        values[f"slope_{name}"] = num(1000 * slope(a["ttft_pts"][m]), 1)
    none = a["review"][LARGE, "none"]
    values["rev0_none"], values["rev2_none"], values["revp_none"] = none.count(0), none.count(2), num(100 * none.count(2) / a["n"], 0)
    values["same_0"], values["n_temp"] = a["same_0"], a["n_temp"]
    values["f1_wrong_max"], values["f1_right_min"] = num(a["f1_wrong_max"]), num(a["f1_right_min"])
    values |= {f"diff_{k}": ci(v) for k, v in a["diff"].items()}
    for x, v in a["temp"].items():
        values[f"tq_{x}"], values[f"ts_{x}"] = ci(v[0]), ci(v[1])
    for r in a["load"]:
        values[f"lat_{r['users']}"] = num(median(r["total_s"]), 1)
        values[f"rate_{r['users']}"] = num(r["output_tokens"] / r["wall_s"], 0)
    values["tok_in"], values["tok_out"] = num(a["tok_in"], 0), num(a["tok_out"], 0)
    for m, (pi, po) in PRICES.items():
        values["cost_" + m.split("-")[1]] = num(1000 * (a["tok_in"] * pi + a["tok_out"] * po) / 1e6)
    values["examples"] = "".join(
        f"<details><summary>{esc(q)}</summary><p><b>{L['ref']}:</b> {esc(a['ref'][q])}</p>" + "".join(
            f"<p><b>{LARGE}, {L[k].lower()}</b> ({L['f1']} {num(r['f1'])}): {esc(r['text'])}</p>"
            for k in MODES for r in a["cell"][LARGE, k] if r["question"] == q) + "</details>"
        for q in EXAMPLES)

    return build_page(1, lang, values)


# Questions shown in full in the report
EXAMPLES = ["can i temporarily unpublish my website and stop billing, then access it later",
            "how can I find my domain information purchased from Wix"]

if __name__ == "__main__":
    a = analyse()
    skip = {"cell", "ref", "tokens", "ttft_pts", "load"}
    for k, v in a.items():
        if k not in skip:
            print(k, v)
    for lang in ("en", "ru"):
        (HERE / f"sprint1_{lang}.html").write_text(render(lang, a))
