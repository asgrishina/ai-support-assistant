#!/usr/bin/env bash
# Download the WixQA files and the Qwen tokenizer into data/raw.
set -euo pipefail
cd "$(dirname "$0")" && mkdir -p raw && cd raw
wix=https://huggingface.co/datasets/Wix/WixQA/resolve/main
curl -fL -o wix_kb_corpus_wix_kb_corpus.jsonl "$wix/wix_kb_corpus/wix_kb_corpus.jsonl" &
curl -fL -o wixqa_simulated_test.jsonl "$wix/wixqa_simulated/test.jsonl" &
curl -fL -o wixqa_expertwritten_test.jsonl "$wix/wixqa_expertwritten/test.jsonl" &
curl -fL -o wixqa_synthetic_test.jsonl "$wix/wixqa_synthetic/test.jsonl" &
curl -fL -o qwen_tokenizer.json https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/resolve/main/tokenizer.json &
for job in $(jobs -p); do wait "$job"; done
