# AI assistant for customer support

[Русская версия](README.ru.md)

A learning and portfolio project in AI engineering. It builds a support assistant in six sprints: an LLM service, search over a real help centre (RAG), an agent with tools, a production service with monitoring, and a quality evaluation.

Data: [WixQA](https://huggingface.co/datasets/Wix/WixQA) (6,221 help articles, 400 questions with reference answers, MIT licence).

![The parts of the system and the ways between them](reports/images/architecture_en.png)

## Results

The first version (simple RAG, Sprint 2) and the final system answered the same 100 questions, which no earlier test had used. The grades are blind. All differences in this table are proven (95 % confidence interval).

| | First version | Final system |
|---|---|---|
| The search finds a correct article | 58 % | 74 % |
| Fully correct drafts | 30 % | 56 % |
| Customers who get a wrong answer | 35 % | 12 % |

- **It knows when to stop.** A self-check decides which drafts the customer sees. The assistant offers to send about every third question to a person.
- **It still needs people.** On 200 test questions, 19 of the 133 sent answers are wrong (14 %). The objective was 10 %.
- **No test attack succeeded** (0 of 36). This is a good sign, but not a proof of security.
- **It runs on one old laptop** with a 2 GB graphics card, and serves about 5 customers per minute.

**Read the [complete report](https://asgrishina.github.io/ai-support-assistant/reports/report_en.html).** It explains the theory from the first token to the running service, the methods and all main results. Claude graded the answers, and no person has checked the grades yet.

## Status

| Sprint | Result | Status |
|---|---|---|
| 1. LLM service | One interface for a local model and the Claude API; measured quality, speed and cost; selected settings | Done, except the Claude measurements |
| 2. RAG | Article chunks, embeddings, vector index, search and answer pipeline, search and answer quality | Done |
| 3. Agent | Tool calls, ReAct loop, guardrails, web access, image input, self-check | Done |
| 4. Production | Containers, queue, batching, monitoring, web page | Done |
| 5. Evaluation | Security tests, judge model, final check on the test questions, improvements, decision on fine-tuning | Done |
| 6. Final system | One start command, automatic restart, release check, final comparison and final report | Done |

## Reports

- **Complete report with detailed theory:** [English](https://asgrishina.github.io/ai-support-assistant/reports/report_en.html), [Russian](https://asgrishina.github.io/ai-support-assistant/reports/report_ru.html)
- Sprint 1: [English](https://asgrishina.github.io/ai-support-assistant/reports/sprint1_en.html), [Russian](https://asgrishina.github.io/ai-support-assistant/reports/sprint1_ru.html)
- Sprint 2: [English](https://asgrishina.github.io/ai-support-assistant/reports/sprint2_en.html), [Russian](https://asgrishina.github.io/ai-support-assistant/reports/sprint2_ru.html)
- Sprint 3: [English](https://asgrishina.github.io/ai-support-assistant/reports/sprint3_en.html), [Russian](https://asgrishina.github.io/ai-support-assistant/reports/sprint3_ru.html)
- Sprint 4: [English](https://asgrishina.github.io/ai-support-assistant/reports/sprint4_en.html), [Russian](https://asgrishina.github.io/ai-support-assistant/reports/sprint4_ru.html)
- Sprint 5: [English](https://asgrishina.github.io/ai-support-assistant/reports/sprint5_en.html), [Russian](https://asgrishina.github.io/ai-support-assistant/reports/sprint5_ru.html)
- Sprint 6, final system: [English](https://asgrishina.github.io/ai-support-assistant/reports/sprint6_en.html), [Russian](https://asgrishina.github.io/ai-support-assistant/reports/sprint6_ru.html)

The same files are in the folder `reports/`. GitHub shows them only as code, so use the links or open the files in a browser.

## Start

You need Linux, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com) and [Docker](https://docs.docker.com/get-docker/). The settings are for a graphics card with 2 GB of memory. The index takes about 25 minutes on a laptop, and you build it only one time. The search model EmbeddingGemma has its own [licence terms](https://ai.google.dev/gemma/terms).

```bash
uv sync
ollama pull qwen3.5:2b-q4_K_M && ollama pull embeddinggemma:300m
bash data/download.sh
uv run pytest
sh deploy/start.sh    # model server, database, search index, service, metrics and dashboard
```

The first start builds the search index. The system needs about 3.5 GB of free memory. After a failure, systemd starts the model server again.

| Address | Content |
|---|---|
| http://localhost:8080 | Page for customers |
| http://localhost:3001 | Dashboard (Grafana) |
| http://localhost:9091/alerts | Alerts (Prometheus) |
| http://localhost:8080/health | Do the model server and the database reply? |

All addresses are open only on your computer. The service has no login, so do not open it to the internet without a protected proxy in front of it.

You can also send a question without the page. The answer contains the steps, the sources and the time of each phase:

```bash
curl localhost:8080/answer -H 'content-type: application/json' \
  -d '{"question": "Is Wix down right now?"}'
```

Read the confirmed tickets and the request log. The service deletes the files of the log after 30 days:

```bash
docker compose exec app cat data/service/tickets.jsonl
docker compose exec app tail -n 5 data/service/requests.jsonl
```

Stop everything with `docker compose down; systemctl --user stop support-models`. The index and the tickets stay.

| Setting | Default | Meaning |
|---|---|---|
| `SLOTS` | 2 | Answers at the same time. Give the same value to `deploy/models.sh`. |
| `MAX_WAITING` | 4 | Places in the queue. The service refuses more requests at once. |
| `NUM_GPU` | 25 | Model layers on the graphics card. 25 means all layers. |

For a change of the code, start only the service: `uv run uvicorn support_assistant.service:app --reload`. It uses the normal Ollama service on port 11434. The cache of that service can fill a memory of 8 GB. So for more than a few questions, start `deploy/models.sh` and set `OLLAMA_URL=http://127.0.0.1:11500`.

To use the Claude API, sign in and select the back end:

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
LLM_BACKEND=claude uv run uvicorn support_assistant.service:app
```

## Repeat the experiments

Run the commands one at a time, because they share one GPU. The experiments of the earlier sprints keep their old settings. They also need the models `snowflake-arctic-embed:33m`, `qwen3-embedding:0.6b`, `qwen2.5:0.5b`, `qwen2.5:1.5b`, `qwen3:1.7b`, `qwen3.5:0.8b`, `qwen3.5:2b`, `all-minilm` and `nomic-embed-text`.

Sprint 1:

```bash
for e in tokens load needle needle5 context temperature; do uv run python experiments/sprint1.py $e; done
uv run python experiments/sprint1.py claude   # costs money
uv run python reports/build_sprint1.py
```

Sprint 2. Delete `results/sprint2/*.jsonl` first, because the commands add rows to these files:

```bash
E=snowflake-arctic-embed:33m; N=full_snowflake-arctic-embed_160
run() { uv run python experiments/sprint2.py "$@"; }
run pool all-minilm 160; run pool nomic-embed-text 160
for size in 80 160 320; do run pool $E $size; done
run full $E 160
for e in rerank ann confirm map; do run $e $N $E; done
run answers rag3 3; run answers rag5 5; run wait
uv run python reports/build_sprint2.py
```

Sprint 3. Delete `results/sprint3/*.jsonl` first. The test screenshots need a Chromium browser:

```bash
M=qwen3.5:2b-q4_K_M
run() { uv run python experiments/sprint3.py "$@"; }
for m in qwen2.5:1.5b qwen3:1.7b qwen3.5:0.8b qwen3.5:2b; do run tools $m; run tools $m final; done
run tools $M final; run speed $M -1 25; run speed qwen3.5:2b -1 14
run queries $M; run check $M; run answers $M; run words $M
run attacks $M; run router $M
run screens /path/to/chromium; run vision $M; run live $M
uv run python reports/build_sprint3.py
```

Sprint 4. Delete `results/sprint4/*.jsonl` first. Each configuration needs a new model server on port 11500, so start and stop it by hand for each block:

```bash
export OLLAMA_URL=http://127.0.0.1:11500 NUM_GPU=25
run() { uv run python experiments/sprint4.py "$@"; }
run threads                                  # needs no model server
# For N = 1 and 2: start the server with "SLOTS=N OLLAMA_FLASH_ATTENTION=1 bash deploy/models.sh 2> server_N.log", then:
run write f16_N N; run slots f16_N N; run server f16_N server_N.log
# For N = 4, add OLLAMA_KV_CACHE_TYPE=q8_0 to the start, and use the label q8_4.
run embed; run simulate
# Start the complete system (see Start), then:
run load normal 5 36 http://127.0.0.1:8080; run load rush 16 56 http://127.0.0.1:8080
bash experiments/sprint4_failures.sh         # stops and starts parts of the system
uv run python reports/build_sprint4.py       # uses results/sprint4/dashboard.png, a picture of the dashboard
```

Sprint 5 compares the new system with the system of Sprint 4. The files `old_agent.py` and `old_guard.py` contain the old code, and the old index comes from Sprint 2 (`run full $E 160`). Delete `results/sprint5/*.jsonl` first. The experiments refuse to use the normal Ollama service, because its cache can fill the memory:

```bash
SLOTS=1 bash deploy/models.sh   # in its own terminal; stop it before the training
export OLLAMA_URL=http://127.0.0.1:11500
run() { uv run python experiments/sprint5.py "$@"; }
run judges; run draw /path/to/chromium
for m in snowflake-arctic-embed:33m embeddinggemma:300m qwen3-embedding:0.6b; do run models $m; done
run questions 800; run pairs; run matrix
for v in current reminder whole+reminder gold+reminder; do run write $v; done
run write new 30 60; run write new+reminder 30 60; run checks; run find
for part in 0 1 harmless; do run attacks old $part; run attacks new $part; done
run final old; run final new; run grade
# The training needs a graphics card. The first start downloads PyTorch (about 7 GB).
D=data/models/finetune
for r in "realistic 0" "realistic 3" "synthetic 1" "both 1"; do
  uv run --script experiments/finetune.py $D $r 2e-5 >> results/sprint5/finetune.jsonl
done
# Start the complete system (see Start), then:
run load
uv run python reports/build_sprint5.py
```

Sprint 6 uses the development answers and grades of Sprint 5. Delete `results/sprint6/*.jsonl` first:

```bash
SLOTS=1 bash deploy/models.sh   # in its own terminal
export OLLAMA_URL=http://127.0.0.1:11500 NUM_GPU=25 SLOTS=2
run() { uv run python experiments/sprint6.py "$@"; }
run search; run write 10 30 60; run write 6 0 30; run write 6 60 100; run limit
run final first; run final new; run grade
# Stop the model server, start the complete system (see Start), then:
run release baseline; run release same; run release "live result"; run load; run examples; sh experiments/sprint6_restart.sh
# Start each version with an error in a second terminal: run broken "old search"
for v in "old search" "no self-check" "short instructions"; do run release "$v" http://127.0.0.1:8081; done
uv run python reports/build_sprint6.py
```

The complete report uses the results of all sprints. Its examples of similarity and word weights come from one short script:

```bash
uv run python experiments/theory.py
uv run python reports/build_report.py
```

## Structure

| Path | Content |
|---|---|
| `src/support_assistant/` | Models, search, RAG, tools, agent, guardrails and the web service |
| `deploy/` | Model server, metrics, alerts and dashboard |
| `experiments/` | One script for each sprint, and `theory.py` for the examples in the complete report |
| `results/` | Raw answers and measurements |
| `reports/` | Reports and the scripts that build them |
| `tests/` | Automatic tests |
