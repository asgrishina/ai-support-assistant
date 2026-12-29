# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch==2.14.1", "sentence-transformers==6.3.0", "accelerate", "datasets"]
# [[tool.uv.index]]
# name = "pytorch"
# url = "https://download.pytorch.org/whl/cu126"
# explicit = true
# [tool.uv.sources]
# torch = { index = "pytorch" }
# ///
"""Fine-tune the embedding model on pairs of a question and the chunk with its answer.

Usage: uv run --script experiments/finetune.py FOLDER NAME EPOCHS LEARNING_RATE
EPOCHS = 0 only checks the model before the training.
FOLDER contains pairs_NAME.jsonl (training), chunks.json (the chunks for the check) and dev.json (questions for the check).
`experiments/sprint5.py pairs` writes these files.
"""

import json
import os
import sys
from pathlib import Path

os.environ["USE_HUB_KERNELS"] = "NO"  # do not download extra program code from the internet

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.losses import MultipleNegativesRankingLoss

PREFIX = "Represent this sentence for searching relevant passages: "
folder, name, epochs, rate = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
model = SentenceTransformer("Snowflake/snowflake-arctic-embed-s", device="cuda")
model.max_seq_length = 256
model[0].auto_model.gradient_checkpointing_enable()  # less memory, but slower: needed for a card with 2 GB
# Numbers with 32 bits: on a GTX 1050, the format with 16 bits is almost four times slower.
chunks, dev = json.loads((folder / "chunks.json").read_text()), json.loads((folder / "dev.json").read_text())


def check(label: str) -> None:
    """The part of the questions with a correct article in the first 1, 3, 6 and 20 chunks."""
    model.eval()
    docs = model.encode([c["text"] for c in chunks], batch_size=64, normalize_embeddings=True)
    asked = model.encode([PREFIX + q["question"] for q in dev], batch_size=64, normalize_embeddings=True)
    ids, order = np.array([c["article_id"] for c in chunks]), np.argsort(-(asked @ docs.T), axis=1)[:, :20]
    for part in sorted({q["set"] for q in dev}):
        found = [[bool(set(ids[o[:k]]) & set(q["gold"])) for k in (1, 3, 6, 20)] for q, o in zip(dev, order) if q["set"] == part]
        print(json.dumps({"name": name, "epoch": label, "rate": rate, "set": part, "hit": np.mean(found, axis=0).round(4).tolist()}), flush=True)


if not epochs:
    check("0")
    sys.exit()
pairs = [json.loads(line) for line in open(folder / f"pairs_{name}.jsonl")]
rng, size = np.random.default_rng(0), 32
loss = MultipleNegativesRankingLoss(model)  # the other passages of the batch are the wrong answers
optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.01)
steps = epochs * (len(pairs) // size)
schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min((s + 1) / (0.1 * steps), (steps - s) / (0.9 * steps)))
for epoch in range(1, epochs + 1):
    model.train()
    order, total = rng.permutation(len(pairs)), 0.0
    for i in range(len(pairs) // size):
        batch = [pairs[j] for j in order[i * size:(i + 1) * size]]
        inputs = [model.preprocess(texts) for texts in ([PREFIX + p["question"] for p in batch], [p["passage"] for p in batch])]
        inputs = [{k: v.to("cuda") if hasattr(v, "to") else v for k, v in x.items()} for x in inputs]
        value = loss(inputs, None)
        value.backward()
        optimizer.step()
        optimizer.zero_grad()
        schedule.step()
        total += value.item()
    print(json.dumps({"name": name, "epoch": epoch, "loss": round(total / (i + 1), 4)}), flush=True)
    check(str(epoch))
model.save(str(folder / name))
