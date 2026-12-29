"""Build the complete report (English and Russian): the theory, the methods and the results of all six sprints.

Usage: uv run python reports/build_report.py
"""

import json
import math
import random
import re
from importlib import import_module
from pathlib import Path
from statistics import mean, pvariance
from unittest.mock import patch

from common import axes, build_page, esc, number_format

import build_sprint6
from support_assistant import agent

HERE = Path(__file__).parent
RESULTS = HERE.parent / "results"
LABELS = {
    "en": {"title": "AI support assistant: complete report", "contents": "Contents", "all": "All sections",
           "tokens": ("My", "domain", "does not", "open"), "reads": "“{}” reads “{}”: {} %", "layer": "Layer {}: {} points",
           "load": "Load ρ, % of the capacity", "times": "Time in the system, as a multiple of one answer", "queue_tip": "Load {} %: {} times",
           "queue": ("Very different answer times", "Our measured answer times"), "check": "Value of the self-check", "answers": "Answers",
           "limit": "limit {}", "gain": "Mean difference, percentage points", "draws": "Draws", "measured": "measured: {}", "bins": "{} to {}: {}",
           "params": ("Vectors of the vocabulary", "Attention, 28 layers", "Feed-forward, 28 layers", "Normalization", "Sum"), "words": "{} words"},
    "ru": {"title": "ИИ-ассистент поддержки: полный отчёт", "contents": "Содержание", "all": "Все разделы",
           "tokens": ("My", "domain", "does not", "open"), "reads": "«{}» читает «{}»: {} %", "layer": "Слой {}: точек {}",
           "load": "Нагрузка ρ, % от мощности", "times": "Время в системе, во сколько раз больше одного ответа", "queue_tip": "Нагрузка {} %: в {} раза",
           "queue": ("Очень разное время ответов", "Наше измеренное время ответов"), "check": "Значение самопроверки", "answers": "Ответы",
           "limit": "порог {}", "gain": "Средняя разность, процентные пункты", "draws": "Выборки", "measured": "измерено: {}", "bins": "от {} до {}: {}",
           "params": ("Векторы словаря", "Внимание, 28 слоёв", "Полносвязная часть, 28 слоёв", "Нормализация", "Сумма"), "words": "{} слов"},
}
# The text cites [[name]]. The number is the position of the first citation.
REFERENCES = {name: f"{text} <a href=\"https://{link}\">{shown or link}</a>" for name, text, link, shown in [
    ("wixqa", "Cohen et al. (2025). WixQA: A Multi-Dataset Benchmark for Enterprise Retrieval-Augmented Generation.", "arxiv.org/abs/2505.08643", ""),
    ("compound", "Zaharia et al. (2024). The Shift from Models to Compound AI Systems.", "bair.berkeley.edu/blog/2024/02/18/compound-ai-systems/", "bair.berkeley.edu"),
    ("bpe", "Sennrich et al. (2015). Neural Machine Translation of Rare Words with Subword Units.", "arxiv.org/abs/1508.07909", ""),
    ("transformer", "Vaswani et al. (2017). Attention Is All You Need.", "arxiv.org/abs/1706.03762", ""),
    ("qwen", "Qwen team (2024). Qwen2.5 Technical Report.", "arxiv.org/abs/2412.15115", ""),
    ("gqa", "Ainslie et al. (2023). GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints.", "arxiv.org/abs/2305.13245", ""),
    ("rope", "Su et al. (2021). RoFormer: Enhanced Transformer with Rotary Position Embedding.", "arxiv.org/abs/2104.09864", ""),
    ("rmsnorm", "Zhang and Sennrich (2019). Root Mean Square Layer Normalization.", "arxiv.org/abs/1910.07467", ""),
    ("glu", "Shazeer (2020). GLU Variants Improve Transformer.", "arxiv.org/abs/2002.05202", ""),
    ("instruct", "Ouyang et al. (2022). Training language models to follow instructions with human feedback.", "arxiv.org/abs/2203.02155", ""),
    ("dpo", "Rafailov et al. (2023). Direct Preference Optimization: Your Language Model is Secretly a Reward Model.", "arxiv.org/abs/2305.18290", ""),
    ("hallucinate", "Kalai et al. (2025). Why Language Models Hallucinate.", "arxiv.org/abs/2509.04664", ""),
    ("nucleus", "Holtzman et al. (2019). The Curious Case of Neural Text Degeneration.", "arxiv.org/abs/1904.09751", ""),
    ("delta", "Yang et al. (2024). Gated Delta Networks: Improving Mamba2 with Delta Rule.", "arxiv.org/abs/2412.06464", ""),
    ("fourbit", "Dettmers and Zettlemoyer (2022). The case for 4-bit precision: k-bit Inference Scaling Laws.", "arxiv.org/abs/2212.09720", ""),
    ("middle", "Liu et al. (2023). Lost in the Middle: How Language Models Use Long Contexts.", "arxiv.org/abs/2307.03172", ""),
    ("rag", "Lewis et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.", "arxiv.org/abs/2005.11401", ""),
    ("sbert", "Reimers and Gurevych (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.", "arxiv.org/abs/1908.10084", ""),
    ("gemma", "Vera et al. (2025). EmbeddingGemma: Powerful and Lightweight Text Representations.", "arxiv.org/abs/2509.20354", ""),
    ("matryoshka", "Kusupati et al. (2022). Matryoshka Representation Learning.", "arxiv.org/abs/2205.13147", ""),
    ("infonce", "van den Oord et al. (2018). Representation Learning with Contrastive Predictive Coding.", "arxiv.org/abs/1807.03748", ""),
    ("dpr", "Karpukhin et al. (2020). Dense Passage Retrieval for Open-Domain Question Answering.", "arxiv.org/abs/2004.04906", ""),
    ("bm25", "Robertson and Zaragoza (2009). The Probabilistic Relevance Framework: BM25 and Beyond.", "doi.org/10.1561/1500000019", "doi:10.1561/1500000019"),
    ("rrf", "Cormack, Clarke and Büttcher (2009). Reciprocal rank fusion outperforms Condorcet and individual rank learning methods.", "doi.org/10.1145/1571941.1572114", "doi:10.1145/1571941.1572114"),
    ("rerank", "Nogueira and Cho (2019). Passage Re-ranking with BERT.", "arxiv.org/abs/1901.04085", ""),
    ("hnsw", "Malkov and Yashunin (2016). Efficient and Robust Approximate Nearest Neighbor Search Using HNSW Graphs.", "arxiv.org/abs/1603.09320", ""),
    ("toolformer", "Schick et al. (2023). Toolformer: Language Models Can Teach Themselves to Use Tools.", "arxiv.org/abs/2302.04761", ""),
    ("react", "Yao et al. (2022). ReAct: Synergizing Reasoning and Acting in Language Models.", "arxiv.org/abs/2210.03629", ""),
    ("agents", "Anthropic (2024). Building effective agents.", "www.anthropic.com/engineering/building-effective-agents", "anthropic.com"),
    ("autogen", "Wu et al. (2023). AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation.", "arxiv.org/abs/2308.08155", ""),
    ("mcp", "Model Context Protocol. Specification.", "modelcontextprotocol.io", ""),
    ("rewrite", "Ma et al. (2023). Query Rewriting for Retrieval-Augmented Large Language Models.", "arxiv.org/abs/2305.14283", ""),
    ("hyde", "Gao et al. (2022). Precise Zero-Shot Dense Retrieval without Relevance Labels.", "arxiv.org/abs/2212.10496", ""),
    ("selfcorrect", "Huang et al. (2023). Large Language Models Cannot Self-Correct Reasoning Yet.", "arxiv.org/abs/2310.01798", ""),
    ("chow", "Chow (1970). On optimum recognition error and reject tradeoff. IEEE Transactions on Information Theory 16(1), 41–46.", "doi.org/10.1109/TIT.1970.1054406", "doi:10.1109/TIT.1970.1054406"),
    ("selective", "Geifman and El-Yaniv (2017). Selective Classification for Deep Neural Networks.", "arxiv.org/abs/1705.08500", ""),
    ("vit", "Dosovitskiy et al. (2020). An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.", "arxiv.org/abs/2010.11929", ""),
    ("llava", "Liu et al. (2023). Visual Instruction Tuning.", "arxiv.org/abs/2304.08485", ""),
    ("indirect", "Greshake et al. (2023). Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection.", "arxiv.org/abs/2302.12173", ""),
    ("adaptive", "Nasr et al. (2025). The Attacker Moves Second: Stronger Adaptive Attacks Bypass Defenses Against LLM Jailbreaks and Prompt Injections.", "arxiv.org/abs/2510.09023", ""),
    ("camel", "Debenedetti et al. (2025). Defeating Prompt Injections by Design.", "arxiv.org/abs/2503.18813", ""),
    ("owasp", "OWASP. Top 10 for LLM Applications 2025.", "genai.owasp.org/llm-top-10/", "genai.owasp.org"),
    ("twelve", "Wiggins (2017). The Twelve-Factor App: Config.", "12factor.net/config", "12factor.net"),
    ("little", "Little (1961). A Proof for the Queuing Formula: L = λW. Operations Research 9(3), 383–387.", "doi.org/10.1287/opre.9.3.383", "doi:10.1287/opre.9.3.383"),
    ("queues", "Harchol-Balter (2013). Performance Modeling and Design of Computer Systems. Cambridge University Press.", "doi.org/10.1017/CBO9781139226424", "doi:10.1017/CBO9781139226424"),
    ("overload", "Beyer et al. (2016). Site Reliability Engineering, chapter 21: Handling Overload.", "sre.google/sre-book/handling-overload/", "sre.google"),
    ("orca", "Yu et al. (2022). Orca: A Distributed Serving System for Transformer-Based Generative Models. OSDI 2022.", "www.usenix.org/conference/osdi22/presentation/yu", "usenix.org"),
    ("vllm", "Kwon et al. (2023). Efficient Memory Management for Large Language Model Serving with PagedAttention.", "arxiv.org/abs/2309.06180", ""),
    ("monitoring", "Beyer et al. (2016). Site Reliability Engineering, chapter 6: Monitoring Distributed Systems.", "sre.google/sre-book/monitoring-distributed-systems/", "sre.google"),
    ("slo", "Beyer et al. (2016). Site Reliability Engineering, chapter 4: Service Level Objectives.", "sre.google/sre-book/service-level-objectives/", "sre.google"),
    ("judge", "Zheng et al. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.", "arxiv.org/abs/2306.05685", ""),
    ("favor", "Panickssery et al. (2024). LLM Evaluators Recognize and Favor Their Own Generations.", "arxiv.org/abs/2404.13076", ""),
    ("bootstrap", "Efron (1979). Bootstrap Methods: Another Look at the Jackknife. The Annals of Statistics 7(1), 1–26.", "doi.org/10.1214/aos/1176344552", "doi:10.1214/aos/1176344552"),
    ("debt", "Sculley et al. (2015). Hidden Technical Debt in Machine Learning Systems. NeurIPS 2015.", "papers.nips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html", "papers.nips.cc"),
    ("mltest", "Breck et al. (2017). The ML Test Score: A Rubric for ML Production Readiness and Technical Debt Reduction.", "research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/", "research.google"),
    ("ragvsft", "Ovadia et al. (2023). Fine-Tuning or Retrieval? Comparing Knowledge Injection in LLMs.", "arxiv.org/abs/2312.05934", ""),
    ("promptagator", "Dai et al. (2022). Promptagator: Few-shot Dense Retrieval From 8 Examples.", "arxiv.org/abs/2209.11755", ""),
    ("lora", "Hu et al. (2021). LoRA: Low-Rank Adaptation of Large Language Models.", "arxiv.org/abs/2106.09685", ""),
    ("qlora", "Dettmers et al. (2023). QLoRA: Efficient Finetuning of Quantized LLMs.", "arxiv.org/abs/2305.14314", ""),
]}


def svg(height: float, parts: list[str]) -> str:
    return f'<svg viewBox="0 0 760 {height:.0f}" role="img">{"".join(parts)}</svg>'


def heat(row_names, col_names, cells, left: int) -> str:
    """A table of numbers with colours. A cell is (text, strength from 0 to 1, tip) or None."""
    width, out = (756 - left) / len(col_names), []
    out += [f'<text x="{left + width * (c + 0.5):.1f}" y="16" text-anchor="middle">{esc(n)}</text>' for c, n in enumerate(col_names)]
    for r, name in enumerate(row_names):
        y = 28 + 42 * r
        out.append(f'<text x="{left - 12}" y="{y + 24}" text-anchor="end">{esc(name)}</text>')
        for c, cell in enumerate(cells[r]):
            x = left + width * c
            if cell:
                out.append(f'<rect x="{x:.1f}" y="{y}" width="{width - 3:.1f}" height="39" rx="4" fill="var(--s1)" fill-opacity="{0.06 + 0.5 * cell[1]:.2f}" data-tip="{esc(cell[2])}"/>'
                           f'<text class="v" x="{x + width / 2:.1f}" y="{y + 24}" text-anchor="middle" pointer-events="none">{cell[0]}</text>')
            else:
                out.append(f'<rect x="{x + 0.5:.1f}" y="{y + 0.5}" width="{width - 4:.1f}" height="38" rx="4" fill="none" stroke="var(--line)" stroke-dasharray="4 4"/>')
    return svg(30 + 42 * len(row_names), out)


def columns(stacks: list[tuple], x_ticks: list[tuple], y_max: float, y_ticks, x_label: str, y_label: str, marks: list[tuple]) -> str:
    """Columns side by side. A stack is ([(colour class, height, tip)]). Ticks and marks have a position from 0 to 1."""
    left, top, h, w = 44, 50, 220, 700
    slot, out = w / len(stacks), [axes(w, h, left, top, y_max, y_ticks, y_label)]
    for i, stack in enumerate(stacks):
        y = top + h
        for colour, value, tip in stack:
            y -= h * value / y_max
            if value:
                out.append(f'<rect class="{colour}" x="{left + slot * i + 1:.1f}" y="{y:.1f}" width="{slot - 2:.1f}" height="{max(h * value / y_max - 1, 0.5):.1f}" data-tip="{esc(tip)}"/>')
    out += [f'<text x="{left + w * p:.1f}" y="{top + h + 20}" text-anchor="middle">{esc(t)}</text>' for p, t in x_ticks]
    for p, text in marks:
        x = left + w * p
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{top - 6}" y2="{top + h}" stroke="var(--text)" stroke-width="1.5" stroke-dasharray="6 4"/>'
                   f'<text class="v" x="{x:.1f}" y="{top - 14}" text-anchor="middle">{esc(text)}</text>')
    out.append(f'<text x="{left + w / 2}" y="{top + h + 42}" text-anchor="middle">{esc(x_label)}</text>')
    return svg(top + h + 50, out)


def legend(items: list[tuple]) -> str:
    return '<div class="legend">' + "".join(f'<span><i style="background:var(--{colour})"></i>{esc(name)}</span>' for colour, name in items) + "</div>"


def rows_html(table: list[list]) -> str:
    return "\n".join("<tr>" + "".join(f"<td{'' if i == 0 else ' class=n'}>{c}</td>" for i, c in enumerate(r)) + "</tr>" for r in table)


def attention(L: dict, num) -> dict:
    """Section 2.3: one attention head with invented vectors of two numbers. The calculation is real."""
    names = L["tokens"]
    queries, keys = [(1.0, 0.5), (1.2, 1.0), (1.5, 0.8), (1.8, 0.6)], [(0.2, 0.1), (1.6, 0.4), (0.3, 1.0), (0.9, 1.1)]
    cells, table = [], []
    for i, q in enumerate(queries):
        score = [q[0] * k[0] + q[1] * k[1] for k in keys[:i + 1]]
        power = [math.exp(s / math.sqrt(2)) for s in score]
        weight = [p / sum(power) for p in power]
        cells.append([(f"{100 * w:.0f} %", w, L["reads"].format(names[i], names[j], round(100 * w))) for j, w in enumerate(weight)] + [None] * (3 - i))
        table = [[names[j], f"({num(k[0], 1)}; {num(k[1], 1)})", num(s), num(s / math.sqrt(2)), f"{100 * w:.0f} %"] for j, (k, s, w) in enumerate(zip(keys, score, weight))]
    return {"fig_attention": heat(names, names, cells, 130), "rows_attention": rows_html(table), "q_open": f"{num(queries[-1][0], 1)}; {num(queries[-1][1], 1)}"}


def model_size(L: dict, num, big) -> dict:
    """Sections 2.4, 2.8 and 2.9: Qwen2.5-1.5B from the numbers in its model file."""
    d, layers, ffn, vocabulary, kv = 1536, 28, 8960, 151936, 256
    parts = [vocabulary * d, layers * (2 * d * d + 2 * d * kv + d + 2 * kv), layers * 3 * d * ffn, (2 * layers + 1) * d]
    parts.append(sum(parts))
    formulas = ("151,936 · 1,536", "28 · (2 · 1,536² + 2 · 1,536 · 256 + 2,048)", "28 · 3 · 1,536 · 8,960", "57 · 1,536", "")
    formulas = [f if big(1000) == "1,000" else f.replace(",", " ") for f in formulas]
    agent_kv = 6 * 2 * 256 * 2 * 2  # 6 layers with full attention, 2 heads, 256 numbers, K and V, 2 bytes
    step = 2 / 15
    return {"rows_params": rows_html([[n, f, num(p / 1e6, 1), f"{100 * p / parts[-1]:.0f} %"] for n, f, p in zip(L["params"], formulas, parts)]), "params": big(parts[-1]),
            "kv_agent": num(agent_kv / 1024, 0), "kv_agent_all": num(agent_kv * 6144 / 1e6, 0), "q_step": num(step, 3), "q_code": round(1.37 / step), "q_back": num(round(1.37 / step) * step - 1, 3),
            "size_16": num(1.88 * 2, 1), "size_5": num(1.88 * 5 / 8, 1), "bandwidth": num(7 * 128 / 8, 0), "speed_limit": num(112 / (1.88 * 5 / 8), 0)}


def vectors(L: dict, num, big) -> dict:
    """Sections 3.3 to 3.5: real vectors and word weights from experiments/theory.py."""
    t = json.loads((RESULTS / "theory.json").read_text())
    short = ("Refund", "Site not live", "Invite people", "Send campaign")
    cells = [[(f"{v:.2f}", v / 0.5, f"{q} / {a}: {v:.2f}") for a, v in zip(t["articles"], line)] for q, line in zip(t["questions"], t["similarity"])]
    power = [math.exp(v / 0.05) for v in t["similarity"][0]]
    share = power[0] / sum(power)
    b = t["bm25"]
    table = [[w["word"], big(w["chunks"]), num(w["idf"], 1), w["count"], num(w["part"]), num(w["score"], 1)] for w in b["words"]]
    assert [words[i] for i, words in enumerate(t["shared"])] == [[], [], ["change"], []]  # the text about Figure 6 says this
    return {"fig_similarity": heat(t["questions"], short, cells, 320), "sim_first": num(t["similarity"][0][0]), "sim_other": num(max(t["similarity"][0][1:])),
            "loss_share": num(100 * share, 1), "loss": num(-math.log(share), 3), "loss_random": num(math.log(4)),
            "rows_bm25": rows_html(table), "bm25_sum": num(sum(w["score"] for w in b["words"]), 1), "bm25_length": b["length"], "bm25_mean": num(b["mean_length"], 0),
            "vectors_mb": num(20530 * t["dimensions"] * 4 / 1e6, 0), "rrf_a": num(1 / 61 + 1 / 65, 4), "rrf_b": num(2 / 62, 4), "rrf_c": num(1 / 61, 4)}


def hnsw(L: dict) -> str:
    """Section 3.7: a real greedy search in random points. Each lower layer contains all points of the layer above it."""
    rng, points = random.Random(1736), []  # points for which the search needs all three layers
    while len(points) < 42:
        p = (rng.uniform(0.05, 0.95), rng.uniform(0.06, 0.94))
        if all(math.dist(p, q) > 0.09 for q in points):
            points.append(p)
    query, here, out = (0.84, 0.2), 0, []
    for panel, count in enumerate((4, 14, 42)):
        near = {i: sorted((j for j in range(count) if j != i), key=lambda j: math.dist(points[i], points[j]))[:3] for i in range(count)}
        links = {frozenset((i, j)) for i in near for j in near[i]}
        way = [here]
        while True:
            options = [j for link in links if way[-1] in link for j in link]
            best = min(options, key=lambda j: math.dist(points[j], query))
            if best == way[-1]:
                break
            way.append(best)
        here = way[-1]
        left, at = 6 + 254 * panel, lambda p, x0=6 + 254 * panel: (x0 + 240 * p[0], 30 + 210 * p[1])
        out.append(f'<rect x="{left}" y="30" width="240" height="210" rx="8" fill="var(--soft)"/><text x="{left}" y="18">{esc(L["layer"].format(2 - panel, count))}</text>')
        line = lambda a, b, style: '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" {}/>'.format(*at(a), *at(b), style)
        out += [line(points[i], points[j], 'stroke="var(--mid)" stroke-width="1"') for i, j in sorted(map(sorted, links))]
        out += [line(points[i], points[j], 'stroke="var(--s2)" stroke-width="3"') for i, j in zip(way, way[1:])]
        for i in range(count):
            (x, y), active = at(points[i]), i in way
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{7 if i in (way[0], way[-1]) else 5}" fill="var(--{"s2" if active else "s1"})"/>')
        x, y = at(query)
        out.append(f'<path d="M{x:.1f},{y - 8:.1f}l8,8l-8,8l-8,-8z" fill="var(--s3)" stroke="var(--bg)" stroke-width="1.5"/>')
    assert here == min(range(42), key=lambda j: math.dist(points[j], query))
    return svg(244, out)


def queue(L: dict, num) -> dict:
    """Section 6.3: the time in a queue with one slot, from the formula of Pollaczek and Khinchine."""
    seconds = [r["seconds"] for r in build_sprint6.rows("slots", 4) if r["slots"] == 1]
    s, spread = mean(seconds), pvariance(seconds) / mean(seconds) ** 2
    time = lambda rho, c: 1 + rho * (1 + c) / (2 * (1 - rho))
    left, top, h, w = 44, 34, 240, 690
    at = lambda rho, value: (left + w * rho, top + h - h * value / 12)
    out = [axes(w, h, left, top, 12, (0, 3, 6, 9, 12), L["times"])]
    out += [f'<text x="{at(p / 100, 0)[0]:.1f}" y="{top + h + 20}" text-anchor="middle">{p}</text>' for p in range(0, 101, 20)]
    for i, c in enumerate((1, spread)):
        line = [(p / 100, time(p / 100, c)) for p in range(0, 97) if time(p / 100, c) <= 12]
        out.append(f'<polyline fill="none" stroke="var(--s{i + 1})" stroke-width="2.5" points="{" ".join("{:.1f},{:.1f}".format(*at(*p)) for p in line)}"/>')
        for rho in (0.5, 0.8, 0.9):
            (x, y), value = at(rho, time(rho, c)), time(rho, c)
            out.append(f'<circle class="f{i + 1}" cx="{x:.1f}" cy="{y:.1f}" r="6" data-tip="{esc(L["queue_tip"].format(round(100 * rho), num(value, 1)))}"/>'
                       f'<text class="v" x="{x + (-10 if i == 0 else 10):.1f}" y="{y + (-8 if i == 0 else 18):.1f}" text-anchor="{"end" if i == 0 else "start"}">{value:.1f}</text>')
    out.append(f'<text x="{left + w / 2}" y="{top + h + 42}" text-anchor="middle">{esc(L["load"])}</text>')
    rho = 5 / 60 * s
    return {"fig_queue": legend([("s1", L["queue"][0]), ("s2", L["queue"][1])]) + svg(top + h + 50, out), "answer_s": num(s, 1), "spread": num(spread),
            "rho_5": num(100 * rho, 0), "queue_5": num(s * time(rho, spread), 0), "queue_5_random": num(s * time(rho, 1), 0)}


def evaluation(L: dict, num, ci, grades: tuple) -> dict:
    """Sections 4.6, 7.3 and 7.4: values of the self-check, and the bootstrap of the final comparison."""
    old, new = build_sprint6.graded(5)["new"], build_sprint6.graded(6)
    checked = [(r["confidence"], old[r["question"]]) for r in build_sprint6.rows("final", 5) if r["system"] == "new"]
    checked += [(r["confidence"], new["new"][r["question"]]) for r in build_sprint6.rows("final") if r["system"] == "new"]
    stacks = []
    for b in range(10):
        part = [g for p, g in checked if min(int(10 * p), 9) == b]
        stacks.append([(f"g{i}", part.count(g), L["bins"].format(b / 10, (b + 1) / 10, f"{grades[i]}, {part.count(g)}")) for i, g in enumerate((2, 1, 0))])
    colours = legend([("s1", grades[0]), ("mid", grades[1]), ("s2", grades[2])])
    figure = columns(stacks, [(t / 10, f"{t / 10:.1f}") for t in range(0, 11, 2)], 60, (0, 20, 40, 60), L["check"], L["answers"],
                     [(agent.MIN_CONFIDENCE, L["limit"].format(num(agent.MIN_CONFIDENCE, 1)))])
    pairs = [(a > b) + 0.5 * (a == b) for a, ga in checked for b, gb in checked if ga == 2 and gb == 0]

    change = [100 * ((new["new"][q] == 2) - (new["first"][q] == 2)) for q in new["new"]]
    rng = random.Random(0)
    draws = [round(mean(rng.choices(change, k=len(change)))) for _ in range(2000)]  # with 100 questions, each mean is a whole number
    inside = sorted(draws)[50], sorted(draws)[1949]
    bars = [[("g0" if inside[0] <= x <= inside[1] else "g1", draws.count(x), f"{x}: {draws.count(x)}")] for x in range(-8, 51)]
    place = lambda x: (x + 8.5) / 59
    boot = columns(bars, [(place(t), str(t)) for t in range(0, 51, 10)], 200, (0, 50, 100, 150, 200), L["gain"], L["draws"],
                   [(place(0), "0"), (place(mean(change)), L["measured"].format(round(mean(change))))])
    return {"fig_check": colours + figure, "check_auc": num(mean(pairs)), "checked": len(checked), "fig_bootstrap": boot,
            "boot_low": inside[0], "boot_high": inside[1], "boot_mean": round(mean(change)), "only_new": change.count(100), "only_first": change.count(-100), "same": change.count(0)}


def sprint_values(lang: str) -> dict:
    """The values of the sprint reports, for example "s2.rows_modes". Each sprint gives them to build_page, so we take them there."""
    out = {}
    for sprint in range(1, 7):
        module = import_module(f"build_sprint{sprint}")
        with patch.object(module, "build_page", lambda sprint, lang, values: values):
            values = module.render(lang, module.analyse()) if sprint == 1 else module.render(lang)
        out |= {f"s{sprint}.{k}": v for k, v in values.items()}
    return out


def cite(page: str) -> str:
    """Replace [[name]] by its number, and write the list of references."""
    order = list(dict.fromkeys(name for group in re.findall(r"\[\[([\w,]+)\]\]", page) for name in group.split(",")))
    assert set(order) == set(REFERENCES), set(order) ^ set(REFERENCES)
    page = re.sub(r"\[\[([\w,]+)\]\]", lambda m: "[" + ", ".join(str(order.index(n) + 1) for n in m[1].split(",")) + "]", page)
    return page.replace("<!--references-->", "<ol>" + "\n".join(f"<li>{REFERENCES[n]}</li>" for n in order) + "</ol>")


def contents(page: str, L: dict) -> str:
    """Give each numbered heading an address, and write the table of contents."""
    page = re.sub(r"<h([23])>(\d+(?:\.\d+)?)", r'<h\1 id="s\2">\2', page)
    found = re.findall(r'<h([23]) id="(s[\d.]+)">(.*?)</h\1>', page)
    items = lambda level: "".join(f'<li><a href="#{link}">{name}</a></li>' for h, link, name in found if h in level)
    style = 'style="list-style:none;padding:0;columns:18em"'
    return page.replace("<!--contents-->", f'<nav><p><b>{L["contents"]}</b></p><ul {style}>{items("2")}</ul>'
                                           f'<details><summary>{L["all"]}</summary><ul {style}>{items("23")}</ul></details></nav>')


def render(lang: str) -> str:
    L = LABELS[lang]
    num, big, ci = number_format(lang)
    own = attention(L, num) | model_size(L, num, big) | vectors(L, num, big) | queue(L, num) | evaluation(L, num, ci, build_sprint6.LABELS[lang]["grades"])
    values = sprint_values(lang) | own | {"title": L["title"], "fig_hnsw": hnsw(L)}
    found, ok_found, ok_missed = values["s6.new_found"] / 100, int(values["s6.ok_found"]) / 100, int(values["s6.ok_missed"]) / 100
    total = found * ok_found + (1 - found) * ok_missed
    assert round(100 * total) == values["s6.new_ok"]  # the text says: as measured
    values["total_calc"] = f"{num(found)} · {num(ok_found)} + {num(1 - found)} · {num(ok_missed)} = {num(total)}"
    return contents(cite(build_page("report", lang, values)), L)


if __name__ == "__main__":
    for lang in ("en", "ru"):
        (HERE / f"report_{lang}.html").write_text(render(lang))
