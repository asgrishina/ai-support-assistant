"""Print answers without variant names, for a blind review against the reference answers.

Usage: uv run python experiments/blind_review.py SPRINT FIRST LAST
Write the grades to results/sprintN/review.json: one string for each question, for example "210", in the printed order.
Sprints 5 and 6 use test questions: read them only after the last change of the system.
Grades: 2 = correct, 1 = partly correct, 0 = wrong or invented.
"""

import json
import random
import sys
from pathlib import Path

from support_assistant import data

RESULTS = Path(__file__).parents[1] / "results"
VARIANTS = {
    1: [("qwen2.5:0.5b", "gold"), ("qwen2.5:1.5b", "gold"), ("qwen2.5:1.5b", "none")],
    2: ["rag3", "rag5", "correct article"],
    3: ["rag", "agent", "team"],
    5: ["old", "new"],
    6: ["first", "new"],
}


def order(sprint: int, i: int) -> list:
    """The hidden order of the variants for question i."""
    return random.Random(1000 * sprint + i).sample(VARIANTS[sprint], len(VARIANTS[sprint]))


def answers(sprint: int) -> dict:
    """{(variant, question): text}"""
    first = [json.loads(line) for line in open(RESULTS / "sprint1" / "context.jsonl")]
    if sprint == 1:
        return {((r["key"]["model"], r["key"]["mode"]), r["key"]["question"]): r["text"] for r in first}
    if sprint == 3:
        return {(r["label"], r["question"]): r["text"]
                for r in map(json.loads, open(RESULTS / "sprint3" / "answers.jsonl"))}
    if sprint >= 5:  # the drafts, before the self-check
        return {(r["system"], r["question"]): r["draft"]
                for r in map(json.loads, open(RESULTS / f"sprint{sprint}" / "final.jsonl"))}
    out = {("correct article", r["key"]["question"]): r["text"] for r in first
           if (r["key"]["model"], r["key"]["mode"]) == ("qwen2.5:1.5b", "gold")}
    for line in open(RESULTS / "sprint2" / "answers.jsonl"):
        r = json.loads(line)
        out[r["label"], r["question"]] = r["text"]
    return out


if __name__ == "__main__":
    sprint, first, last = map(int, sys.argv[1:])
    part = [q for s in ("expert", "simulated") for q in data.split(s)[1]] if sprint >= 5 else data.split("simulated")[0]
    ref = {q["question"]: q["answer"] for q in part}
    texts = answers(sprint)
    questions = list(dict.fromkeys(q for _, q in texts))
    for i in range(first, last):
        print(f"### {i} {questions[i]}\nREF: {ref[questions[i]]}")
        for letter, variant in zip("ABC", order(sprint, i)):
            print(f"{letter}: {' '.join(texts[variant, questions[i]].split())}")
