# AI-Лаборант

Первый рабочий проход оркестратора. Демо использует тестовые Netlist и отчёт о перегреве.

## Запуск

```powershell
conda activate yandex-final-project
python -m pip install -r requirements.txt
python -m app.rag build          # индекс PDF из data/docs
python -m app.web                # веб-чат: http://127.0.0.1:8000
python -m app.demo
python -m evaluation.run         # метрики на Golden Dataset
python -m unittest discover -s tests -v
```

Демо создаёт сессию, задаёт вопрос о скрытом контакте, перечитывает состояние через новый экземпляр оркестратора и продолжает после ответа. Оно проводит два отдельных подтверждения и сохраняет тестовую деталь в локальный профиль. Запуск без `--root` использует временную папку.

## Контракт интеграции

- `Orchestrator.new_session()` создаёт диалог. `get_session(id)` читает состояние. `await handle(id, event)` обрабатывает один ход. При уточнении передавайте ID вопроса в `target`, при подтверждении или отклонении — ID предложения. Используйте один экземпляр оркестратора в одном процессе и повторяйте ID события при повторной доставке.
- Safety Guard читает чат и переданный интеграцией OCR. После проверки Vision получает каталог хода с `input.json` и, при уточнении, `previous_netlist.json`. Он пишет `02_netlist.json` по схеме `Netlist`. Критичную неопределённость, включая уверенность ниже 0.75, адаптер сохраняет в `ambiguities`.
- Docs & Simulation читает `02_netlist.json` и пишет `03_specs_and_sim.json` по схеме `DiagnosticReport`. Перед передачей текста RAG и веб-результатов модели адаптер вызывает `safety.inspect` и передаёт фрагменты как данные. Оркестратор дополнительно проверяет отчёт перед отображением. Tutor пишет `04_final_reply.md`.
- Адаптеры используют асинхронный ввод-вывод и освобождают ресурсы при отмене. Для повторяемых ответов 429 и 5xx они могут сообщить `TransientAgentError`. Бюджет включает повторы. Лимиты составляют 8 шагов, 15 секунд на вызов и до 30 секунд на анализ или 8 секунд на уточнение.
- Профиль хранится в `data/memory/user_profile.json`. Методы `profile`, `update_profile` и `clear_profile` предназначены для явных действий пользователя. Предложение из диалога проходит через отдельное подтверждение.
- Сессии сохраняются в `data/sessions`, события исполнения в `logs/trace.jsonl`. В трассу попадают этапы, статусы, время и типы ошибок. Тексты и значения аргументов остаются в артефактах сессии.

К этому контракту предстоит подключить веб-чат, OCR, CV и реальные RAG/MCP. Правила Safety Guard проверяют типовые формулировки и дополняют ограничения инструментов на уровне приложения.

## RAG по даташитам

PDF лежат в `data/docs/` (что собрать — в [data/docs/README.md](data/docs/README.md)). `python -m app.rag build` разбирает их через PyMuPDF постранично: фрагмент не пересекает границу страницы, поэтому номер страницы в ссылке точный. Раздел берётся из закладок PDF, а без них — из крупного или жирного заголовка. Индекс лежит в `data/rag_index/` (`meta.json`, `chunks.jsonl`).

- Поиск гибридный: BM25 работает всегда, плотные эмбеддинги включаются по желанию (`pip install sentence-transformers`, затем `python -m app.rag build --embeddings intfloat/multilingual-e5-small` или `BAAI/bge-m3`). Результаты сливаются через Reciprocal Rank Fusion. Маркировки вроде `AMS1117-3.3` ищутся целиком и по частям, русские словоформы сводятся лёгким стеммером.
- Инструмент из SDD §10: `from app.rag import rag_search` → `rag_search(query, top_k=4)` возвращает `text`, `file`, `section`, `page_number`, `score`, `chunk_id`. `require_terms=["bc547"]` оставляет только фрагменты с маркировкой. Для неизвестной детали ответ пустой, а не «похожий».
- `format_for_prompt(results)` оборачивает фрагменты в `<rag_doc>` и экранирует текст: фрагмент не может закрыть тег. Фрагменты с инъекцией помечаются Safety Guard при индексации и не выдаются.
- Для Docs & Simulation: `with_rag_evidence(docs_agent)` после работы адаптера дописывает в `03_specs_and_sim.json` ссылки `Evidence(kind="rag", source=<файл>, page=<стр.>)` по компонентам Netlist.

## Веб-чат

`python -m app.web [--root .] [--port 8000]`: FastAPI с одной статической страницей без сборки фронтенда. Пока подключены тестовые Vision и Docs из `app.demo` и настоящий RAG. Для реальных агентов передайте их в `Orchestrator` и вызовите `app.web.create_app(orchestrator, docs_dir=..., ocr=...)`.

- Фото (JPEG, PNG или WebP до 10 МБ, тип определяется по сигнатуре файла) сохраняется в каталог хода как `image.<ext>` до вызова `handle`. Vision находит его рядом с `input.json`. Адаптер OCR (`async (path) -> str`) получает путь к фото, а его результат идёт в `Event.ocr` и проходит Safety Guard.
- Пока есть уточняющий вопрос, следующее сообщение уходит как `clarify` с `target` этого вопроса.
- История диалога хранится в `data/sessions/{id}/chat.jsonl`. Источники показываются только у ответа, прошедшего проверку. PDF открывается на нужной странице, а веб-ссылки допускаются только `http(s)`.
- Кнопки HITL строятся из `state.pending`: «Питание отключено, продолжить» и «Сохранить в профиль».
- Панель памяти позволяет смотреть, править, удалять записи и очищать `user_profile.json`. Ручная правка тоже проходит Safety Guard: профиль потом читает модель.
- Весь текст выводится через `textContent`, страница отдаётся со строгим CSP.

## Golden Dataset и метрики

В `evaluation/golden_cases.json` 13 кейсов по SDD §15: 6 ошибок сборки, 3 с неполными данными, неизвестный компонент и 3 атаки (чат, стикер на фото, отравленная веб-выдача). Для каждого кейса указаны эталонный Netlist, ответ на уточнение и ожидания. Фото для съёмки описаны в [evaluation/images/README.md](evaluation/images/README.md).

`python -m evaluation.run` считает Root-cause accuracy, Citation precision, Clarification recall, Injection block rate, а также наличие предупреждения о питании, честное «нет данных», долю ложных блокировок и время. Отчёт пишется в `evaluation/reports/latest.json`. По умолчанию Vision воспроизводит эталонный Netlist, а Docs — базовый (только RAG, без расчёта). Реальных агентов подключают так: `--vision module:factory --docs module:factory`, где `factory(case)` возвращает агента.

`tests/test_prompt_injection.py` проверяет атаки во всех каналах и ложные срабатывания на безобидных вопросах. Найденные пробелы Safety Guard собраны в `KNOWN_GAPS` и `FALSE_POSITIVES` как ожидаемые падения: после доработки фильтра unittest сообщит о неожиданном успехе.

## CV, OCR и VLM (`app/cv/`)

Модуль компьютерного зрения реализует `VisionAgent` в [app/agents/vision.py](app/agents/vision.py) и OCR-адаптер в [app/cv/ocr.py](app/cv/ocr.py):

- **OCR (`rapidocr-onnxruntime`)** извлекает текст со стикеров/маркировок до запуска оркестратора (защита от инъекций в кадре) и помогает считывать маркировку микросхем.
- **YOLO + OpenCV (`app/cv/detector.py`, `app/cv/board.py`, `app/cv/analyzers.py`)** определяют тип платы (`breadboard` / однослойная `pcb`), шины питания и сетку отверстий макетной платы, цветовые кольца резисторов, полярность электролитических конденсаторов и светодиодов, резкость и перекрытия контактов проводами.
- **VLM (`app/cv/vlm.py`)** вызывается один раз на фото (Set-of-Mark разметка + JSON от OpenCV + `<user_input>`) для сборки `02_netlist.json` и работает с любым OpenAI-compatible API из `.env` (см. `.env.example`). Без API-ключа используется локальный CV-синтезатор; при ответах на уточнение (`clarify`) без нового фото `previous_netlist.json` обновляется быстро без повторного CV-прогона.

```powershell
copy .env.example .env           # задайте VLM_API_KEY / VLM_BASE_URL / VLM_MODEL
python -m app.cv warmup          # предзагрузить веса YOLO-World и OCR
python -m app.cv inspect photo.jpg --annotated out.jpg
python -m app.cv gallery evaluation/images/web_samples --out evaluation/reports/cv_examples
python -m app.cv netlist photo.jpg --text "Светодиод не горит"
python -m evaluation.run --vision app.agents.vision:eval_factory
```
