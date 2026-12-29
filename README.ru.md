# ИИ-ассистент для службы поддержки

[English version](README.md)

Учебный проект по AI engineering для портфолио. За шесть спринтов он создаёт ассистента поддержки: LLM-сервис, поиск по реальному справочному центру (RAG), агента с инструментами, продакшн-сервис с мониторингом и оценку качества.

Данные: [WixQA](https://huggingface.co/datasets/Wix/WixQA) (6 221 статья справки, 400 вопросов с эталонными ответами, лицензия MIT).

![Части системы и связи между ними](reports/images/architecture_ru.png)

## Результаты

Первая версия (простой RAG, спринт 2) и итоговая система ответили на одни и те же 100 вопросов, которых не было в прежних тестах. Оценки слепые. Все различия в таблице доказаны (95 % доверительный интервал).

| | Первая версия | Итоговая система |
|---|---|---|
| Поиск находит верную статью | 58 % | 74 % |
| Полностью верные черновики | 30 % | 56 % |
| Клиенты, получившие неверный ответ | 35 % | 12 % |

- **Она знает, когда остановиться.** Самопроверка решает, какие черновики увидит клиент. Примерно каждый третий вопрос ассистент предлагает передать человеку.
- **Люди всё ещё нужны.** На 200 тестовых вопросах неверны 19 из 133 отправленных ответов (14 %). Целью было 10 %.
- **Ни одна тестовая атака не удалась** (0 из 36). Это хороший знак, но не доказательство безопасности.
- **Она работает на одном старом ноутбуке** с видеокартой на 2 ГБ и обслуживает около 5 клиентов в минуту.

**Прочитайте [полный отчёт](https://asgrishina.github.io/ai-support-assistant/reports/report_ru.html).** Он объясняет теорию от первого токена до работающего сервиса, методы и все главные результаты. Ответы оценивал Claude, и ни один человек эти оценки ещё не проверил.

## Состояние

| Спринт | Результат | Статус |
|---|---|---|
| 1. LLM-сервис | Один интерфейс для локальной модели и Claude API; измерены качество, скорость и стоимость; выбраны настройки | Готов, кроме измерений Claude |
| 2. RAG | Фрагменты статей, эмбеддинги, векторный индекс, поиск и генерация ответа, оценка поиска и ответов | Готов |
| 3. Агент | Вызов инструментов, цикл ReAct, guardrails, доступ в интернет, изображения, самопроверка | Готов |
| 4. Продакшн | Контейнеры, очередь, батчинг, мониторинг, веб-страница | Готов |
| 5. Оценка | Тесты безопасности, модель-судья, финальная проверка на тестовых вопросах, улучшения, решение о дообучении | Готов |
| 6. Итоговая система | Одна команда запуска, автоматический перезапуск, проверка перед выпуском, финальное сравнение и отчёт | Готов |

## Отчёты

- **Полный отчёт с подробной теорией:** [английский](https://asgrishina.github.io/ai-support-assistant/reports/report_en.html), [русский](https://asgrishina.github.io/ai-support-assistant/reports/report_ru.html)
- Спринт 1: [английский](https://asgrishina.github.io/ai-support-assistant/reports/sprint1_en.html), [русский](https://asgrishina.github.io/ai-support-assistant/reports/sprint1_ru.html)
- Спринт 2: [английский](https://asgrishina.github.io/ai-support-assistant/reports/sprint2_en.html), [русский](https://asgrishina.github.io/ai-support-assistant/reports/sprint2_ru.html)
- Спринт 3: [английский](https://asgrishina.github.io/ai-support-assistant/reports/sprint3_en.html), [русский](https://asgrishina.github.io/ai-support-assistant/reports/sprint3_ru.html)
- Спринт 4: [английский](https://asgrishina.github.io/ai-support-assistant/reports/sprint4_en.html), [русский](https://asgrishina.github.io/ai-support-assistant/reports/sprint4_ru.html)
- Спринт 5: [английский](https://asgrishina.github.io/ai-support-assistant/reports/sprint5_en.html), [русский](https://asgrishina.github.io/ai-support-assistant/reports/sprint5_ru.html)
- Спринт 6, итоговая система: [английский](https://asgrishina.github.io/ai-support-assistant/reports/sprint6_en.html), [русский](https://asgrishina.github.io/ai-support-assistant/reports/sprint6_ru.html)

Те же файлы лежат в папке `reports/`. GitHub показывает их только как код, поэтому пользуйтесь ссылками или открывайте файлы в браузере.

## Запуск

Нужны Linux, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com) и [Docker](https://docs.docker.com/get-docker/). Настройки рассчитаны на видеокарту с 2 ГБ памяти. Построение индекса занимает около 25 минут на ноутбуке и нужно только один раз. У модели поиска EmbeddingGemma собственные [условия лицензии](https://ai.google.dev/gemma/terms).

```bash
uv sync
ollama pull qwen3.5:2b-q4_K_M && ollama pull embeddinggemma:300m
bash data/download.sh
uv run pytest
sh deploy/start.sh    # сервер моделей, база, поисковый индекс, сервис, метрики и панель
```

При первом запуске строится поисковый индекс. Системе нужно около 3,5 ГБ свободной памяти. После сбоя systemd сам запускает сервер моделей снова.

| Адрес | Содержание |
|---|---|
| http://localhost:8080 | Страница для клиентов |
| http://localhost:3001 | Панель (Grafana) |
| http://localhost:9091/alerts | Оповещения (Prometheus) |
| http://localhost:8080/health | Отвечают ли сервер модели и база данных? |

Все адреса открыты только на вашем компьютере. В сервисе нет входа по паролю, поэтому не открывайте его в интернет без защищённого прокси.

Вопрос можно отправить и без страницы. В ответе есть шаги, источники и время каждого этапа:

```bash
curl localhost:8080/answer -H 'content-type: application/json' \
  -d '{"question": "Is Wix down right now?"}'
```

Посмотреть подтверждённые обращения и журнал запросов. Файлы журнала сервис удаляет через 30 дней:

```bash
docker compose exec app cat data/service/tickets.jsonl
docker compose exec app tail -n 5 data/service/requests.jsonl
```

Остановить всё: `docker compose down; systemctl --user stop support-models`. Индекс и обращения сохранятся.

| Настройка | По умолчанию | Значение |
|---|---|---|
| `SLOTS` | 2 | Число одновременных ответов. Задайте то же значение для `deploy/models.sh`. |
| `MAX_WAITING` | 4 | Места в очереди. Остальные запросы сервис сразу отклоняет. |
| `NUM_GPU` | 25 | Слои модели на видеокарте. 25 — все слои. |

При изменении кода запускайте только сервис: `uv run uvicorn support_assistant.service:app --reload`. Он использует обычную службу Ollama на порту 11434. Кэш этой службы может заполнить память в 8 ГБ. Поэтому, если вопросов больше нескольких, запустите `deploy/models.sh` и задайте `OLLAMA_URL=http://127.0.0.1:11500`.

Чтобы использовать Claude API, войдите в аккаунт и выберите этот вариант:

```bash
ant auth login   # или задайте ANTHROPIC_API_KEY; ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
LLM_BACKEND=claude uv run uvicorn support_assistant.service:app
```

## Повтор экспериментов

Запускайте команды по одной: они используют одну видеокарту. Эксперименты прежних спринтов сохраняют свои старые настройки. Для них нужны также модели `snowflake-arctic-embed:33m`, `qwen3-embedding:0.6b`, `qwen2.5:0.5b`, `qwen2.5:1.5b`, `qwen3:1.7b`, `qwen3.5:0.8b`, `qwen3.5:2b`, `all-minilm` и `nomic-embed-text`.

Спринт 1:

```bash
for e in tokens load needle needle5 context temperature; do uv run python experiments/sprint1.py $e; done
uv run python experiments/sprint1.py claude   # платный запуск
uv run python reports/build_sprint1.py
```

Спринт 2. Сначала удалите `results/sprint2/*.jsonl`: команды добавляют строки в эти файлы.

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

Спринт 3. Сначала удалите `results/sprint3/*.jsonl`. Для тестовых скриншотов нужен браузер Chromium:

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

Спринт 4. Сначала удалите `results/sprint4/*.jsonl`. Каждой конфигурации нужен новый сервер модели на порту 11500, поэтому запускайте и останавливайте его вручную для каждого блока:

```bash
export OLLAMA_URL=http://127.0.0.1:11500 NUM_GPU=25
run() { uv run python experiments/sprint4.py "$@"; }
run threads                                  # сервер модели не нужен
# Для N = 1 и 2: запустите сервер командой "SLOTS=N OLLAMA_FLASH_ATTENTION=1 bash deploy/models.sh 2> server_N.log", затем:
run write f16_N N; run slots f16_N N; run server f16_N server_N.log
# Для N = 4 добавьте к запуску OLLAMA_KV_CACHE_TYPE=q8_0, метка — q8_4.
run embed; run simulate
# Запустите всю систему (см. «Запуск»), затем:
run load normal 5 36 http://127.0.0.1:8080; run load rush 16 56 http://127.0.0.1:8080
bash experiments/sprint4_failures.sh         # останавливает и запускает части системы
uv run python reports/build_sprint4.py       # берёт results/sprint4/dashboard.png — снимок панели
```

Спринт 5 сравнивает новую систему с системой спринта 4. Старый код лежит в файлах `old_agent.py` и `old_guard.py`, а старый индекс создаёт спринт 2 (`run full $E 160`). Сначала удалите `results/sprint5/*.jsonl`. Эксперименты не работают с обычной службой Ollama, потому что её кэш может заполнить память:

```bash
SLOTS=1 bash deploy/models.sh   # в отдельном терминале; остановите перед обучением
export OLLAMA_URL=http://127.0.0.1:11500
run() { uv run python experiments/sprint5.py "$@"; }
run judges; run draw /path/to/chromium
for m in snowflake-arctic-embed:33m embeddinggemma:300m qwen3-embedding:0.6b; do run models $m; done
run questions 800; run pairs; run matrix
for v in current reminder whole+reminder gold+reminder; do run write $v; done
run write new 30 60; run write new+reminder 30 60; run checks; run find
for part in 0 1 harmless; do run attacks old $part; run attacks new $part; done
run final old; run final new; run grade
# Для обучения нужна видеокарта. Первый запуск скачивает PyTorch (около 7 ГБ).
D=data/models/finetune
for r in "realistic 0" "realistic 3" "synthetic 1" "both 1"; do
  uv run --script experiments/finetune.py $D $r 2e-5 >> results/sprint5/finetune.jsonl
done
# Запустите всю систему (см. «Запуск»), затем:
run load
uv run python reports/build_sprint5.py
```

Спринт 6 использует ответы на вопросы для разработки и оценки спринта 5. Сначала удалите `results/sprint6/*.jsonl`:

```bash
SLOTS=1 bash deploy/models.sh   # в отдельном терминале
export OLLAMA_URL=http://127.0.0.1:11500 NUM_GPU=25 SLOTS=2
run() { uv run python experiments/sprint6.py "$@"; }
run search; run write 10 30 60; run write 6 0 30; run write 6 60 100; run limit
run final first; run final new; run grade
# Остановите сервер моделей, запустите всю систему (см. «Запуск»), затем:
run release baseline; run release same; run release "live result"; run load; run examples; sh experiments/sprint6_restart.sh
# Каждую версию с ошибкой запускайте во втором терминале: run broken "old search"
for v in "old search" "no self-check" "short instructions"; do run release "$v" http://127.0.0.1:8081; done
uv run python reports/build_sprint6.py
```

Полный отчёт использует результаты всех спринтов. Примеры близости и веса слов для него вычисляет один короткий скрипт:

```bash
uv run python experiments/theory.py
uv run python reports/build_report.py
```

## Структура

| Путь | Содержание |
|---|---|
| `src/support_assistant/` | Модели, поиск, RAG, инструменты, агент, защита и веб-сервис |
| `deploy/` | Сервер модели, метрики, оповещения и панель |
| `experiments/` | Один скрипт на каждый спринт и `theory.py` для примеров полного отчёта |
| `results/` | Исходные ответы и измерения |
| `reports/` | Отчёты и скрипты, которые их собирают |
| `tests/` | Автоматические тесты |
