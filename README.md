# AI-Лаборант

Веб-чат помогает разобраться в неисправности схемы по фотографии, документации и результатам расчёта. Демо использует тестовые Netlist и отчёт о перегреве.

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

- `Orchestrator.new_session()` создаёт диалог. `get_session(id)` читает состояние. `await handle(id, event)` обрабатывает один ход. При уточнении передавайте ID вопроса в `target` и ID хода, выпустившего вопрос, в `question_turn`. При подтверждении или отклонении передавайте ID предложения в `target`. Используйте один экземпляр оркестратора в одном процессе и повторяйте ID события при повторной доставке.
- Safety Guard читает чат и переданный интеграцией OCR. После проверки Vision получает каталог хода с `input.json` и, при уточнении, `previous_netlist.json`. Он пишет `02_netlist.json` по схеме `Netlist`. Критичную неопределённость, включая уверенность ниже 0.75, адаптер сохраняет в `ambiguities`.
- Docs & Simulation читает `02_netlist.json` и пишет `03_specs_and_sim.json` по схеме `DiagnosticReport`. Перед передачей текста RAG и веб-результатов модели адаптер вызывает `safety.inspect` и передаёт фрагменты как данные. Оркестратор дополнительно проверяет отчёт перед отображением. Tutor пишет `04_final_reply.md`.
- Адаптеры используют асинхронный ввод-вывод и освобождают ресурсы при отмене. Для повторяемых ответов 429 и 5xx они могут сообщить `TransientAgentError`. Бюджет включает повторы. По умолчанию лимиты составляют 8 шагов, до 60 секунд на вызов, до 90 секунд на анализ и до 20 секунд на уточнение (настраиваются в `.env` через `VLM_TIMEOUT_SECONDS` и `ORCH_*_TIMEOUT_SECONDS`).
- Профиль хранится в `data/memory/user_profile.json`. Методы `profile`, `update_profile` и `clear_profile` предназначены для явных действий пользователя. Предложение из диалога проходит через отдельное подтверждение.
- Сессии сохраняются в `data/sessions`, события исполнения в `logs/trace.jsonl`. Запись `stage=transition` содержит длительность хода от входа в оркестратор, включая OCR, и суммарный расход токенов, когда его вернул провайдер. Тексты и значения аргументов остаются в артефактах сессии.

Веб-чат использует этот контракт с OCR, CV, локальным RAG и FastMCP-сервером `circuit-mcp` (`simulate_circuit`, `check_limits`, `search_web_datasheet`). Правила Safety Guard проверяют типовые формулировки.

## Лимиты диагностики

Одна диагностика включает первое сообщение, уточнения с фотографиями или без них и запросы пояснить предыдущий отчёт. Новая самостоятельная проверка получает отдельный бюджет. Подтверждение действий и перезапуск не сбрасывают счётчики в `state.json`.

| Параметр в .env | По умолчанию | Правило |
|---|---:|---|
| `DIAGNOSIS_MAX_TOKENS` | 64000 | Общий бюджет входа и ответа для Vision и Tutor, положительное целое |
| `MAX_CLARIFICATIONS` | 4 | Максимум последовательных вопросов агента, 0 отключает вопросы |

Перед отправкой запроса клиент оставляет запас под входные данные и ограничивает длину ответа остатком бюджета. Оценка входа учитывает байты UTF-8, 2048 токенов на изображение и служебный запас. Реальная токенизация зависит от провайдера. После ответа учитывается `usage`. Если статистики нет, учитывается весь резерв и в трассе появляется `estimated_usage=true`. Последний вызов может выйти за оценку. Лимит приложения не гарантирует жёсткий предел списания у провайдера.

Если бюджета не хватает на Tutor, чат показывает локальный ответ. При нехватке на обязательный запрос Vision или необходимости задать лишний вопрос проверка останавливается со статусом `limit_reached`. Ответ на последний разрешённый вопрос ещё может завершить диагностику. В журнале `transition` поля `diagnosis_tokens`, `remaining_tokens` и `clarification_count` относятся ко всей проверке, а `total_tokens` относится только к текущему ходу.

Для ручных испытаний есть [12 фотографий с разбором шести неисправностей](evaluation/images/diagnostics/README.md). Для проверки ограничения вопросов можно запустить `python -m app.web --vision demo` с `MAX_CLARIFICATIONS=1`, отправить «Светодиод не горит» и ответить «Не знаю». Вместо второго уточнения чат сообщит об остановке.

## Tutor, память и проверка вызовов

В режиме `--vision real` при доступной VLM включён дополнительный текстовый запрос на каждый анализ и уточнение. Tutor использует тот же адрес и ключ. По умолчанию модель совпадает с `VLM_MODEL`. Отдельную текстовую модель можно указать в `TUTOR_MODEL`. Лимит ответа задаёт `TUTOR_MAX_COMPLETION_TOKENS` (по умолчанию 512). Отключить дополнительные запросы можно через `TUTOR_ENABLED=false`. После изменения .env перезапустите сервер. В демо Tutor работает локально.

Текстовой модели передаются исходный симптом, текущая реплика, до четырёх предыдущих пар сообщений этого диалога, уровень знаний, единицы, первые 20 деталей и последние пять ошибок из профиля. Также передаются сведения о схеме, уточнение либо сводка расчёта и до пяти фрагментов источников. Профиль общий для локальной установки. История одного диалога не переносится в другой. При ошибке модели или отклонении её текста остаётся локальный ответ.

Для проверки сохраните в профиле уровень «начинающий», откройте новый диалог и напишите «Конденсатор греется». Предупреждение видно уже во время ожидания. После диагностики можно спросить «Почему это происходит?» или «Объясни подробнее». Для этих формулировок без нового фото оркестратор использует предыдущий отчёт и сохраняет ожидающие подтверждения. Для другой схемы откройте новый чат.

В PowerShell запустите наблюдение перед отправкой сообщения.

```powershell
Get-Content -Encoding UTF8 logs/trace.jsonl -Tail 0 -Wait |
    ForEach-Object { $_ | ConvertFrom-Json } |
    Format-List turn_id,stage,tool,outcome,error_type,error_code,http_status,duration_ms,history_pairs,has_profile,total_tokens,estimated_rub
```

- `tutor_context` показывает количество пар реплик и наличие сведений профиля. `tutor_llm` и `vlm` содержат отдельные HTTP-результаты. Если после успешного HTTP-ответа виден `tutor_safety=blocked`, ответ модели не показан. `tutor=fallback` означает переход к локальному тексту.
- `rag` показывает число найденных источников. Для вызовов из оркестратора `mcp` содержит имя инструмента, количество аргументов и сводку результата без исходного текста. Время подэтапов входит в длительность родительского этапа.
- Для итогов суммируйте только `transition`. Чат показывает длительность обработки и доступные счётчики токенов. Для оценки расходов задайте тарифы за 1000 токенов в рублях в .env по образцу .env.example для обеих моделей. Оценка не учитывает кеширование и скидки. Без ставок или статистики провайдера стоимость не выводится.

## RAG по даташитам

PDF лежат в `data/docs/` (что собрать — в [data/docs/README.md](data/docs/README.md)). `python -m app.rag build` разбирает их через PyMuPDF постранично: фрагмент не пересекает границу страницы, поэтому номер страницы в ссылке точный. Раздел берётся из закладок PDF, а без них — из крупного или жирного заголовка. Индекс лежит в `data/rag_index/` (`meta.json`, `chunks.jsonl`).

- Поиск гибридный: BM25 работает всегда, плотные эмбеддинги включаются по желанию (`pip install sentence-transformers`, затем `python -m app.rag build --embeddings intfloat/multilingual-e5-small` или `BAAI/bge-m3`). Результаты сливаются через Reciprocal Rank Fusion. Маркировки вроде `AMS1117-3.3` ищутся целиком и по частям, русские словоформы сводятся лёгким стеммером.
- Инструмент из SDD §10: `from app.rag import rag_search` → `rag_search(query, top_k=4)` возвращает `text`, `file`, `section`, `page_number`, `score`, `chunk_id`. `require_terms=["bc547"]` оставляет только фрагменты с маркировкой. Для неизвестной детали ответ пустой, а не «похожий».
- `format_for_prompt(results)` оборачивает фрагменты в `<rag_doc>` и экранирует текст: фрагмент не может закрыть тег. Фрагменты с инъекцией помечаются Safety Guard при индексации и не выдаются.
- Для Docs & Simulation: `with_rag_evidence(docs_agent)` после работы адаптера дописывает в `03_specs_and_sim.json` ссылки `Evidence(kind="rag", source=<файл>, page=<стр.>)` по компонентам Netlist.

## Веб-чат

`python -m app.web [--root .] [--port 8000]`: FastAPI с одной статической страницей без сборки фронтенда. Режим `--vision real` использует CV, OCR и FastMCP `Docs & Simulation` (`app.agents.docs:docs_agent`), `--vision demo` воспроизводит тестовый Netlist и тестовый отчёт Docs. Локальный RAG доступен в обоих режимах.

- Фото (JPEG, PNG или WebP до 10 МБ, тип определяется по сигнатуре файла) сохраняется в каталог хода как `image.<ext>` до вызова `handle`. Vision находит его рядом с `input.json`. Оркестратор запускает OCR в бюджете хода и передаёт распознанный текст в Safety Guard до Vision.
- Пока есть уточняющий вопрос, веб-чат отправляет ответ с ID хода, выпустившего вопрос. На ответ из устаревшей вкладки API возвращает `409` и сохраняет текущий вопрос.
- История диалога хранится в `data/sessions/{id}/chat.jsonl`. Источники показываются только у ответа, прошедшего проверку. PDF открывается на нужной странице, а веб-ссылки допускаются только `http(s)`.
- Кнопки HITL строятся из `state.pending`: «Питание отключено, продолжить» и «Сохранить в профиль». После перезапуска ожидающие решения доступны в том же диалоге. Принятое или отклонённое решение сохраняется отдельным ходом с `input.json` и `04_final_reply.md`. Повторная отправка решения через API получает `409`.
- Панель памяти позволяет смотреть, править, удалять записи и очищать `user_profile.json`. Ручная правка тоже проходит Safety Guard: профиль потом читает модель.
- Весь текст выводится через `textContent`, страница отдаётся со строгим CSP.

### Проверка оркестратора, памяти и подтверждений

```powershell
conda run --no-capture-output -n yandex-final-project python -X utf8 -m unittest tests.test_web tests.test_workflow tests.test_cv -v
conda run --no-capture-output -n yandex-final-project python -X utf8 -m app.web --vision demo --root "$env:TEMP/ai-lab-acceptance"
```

1. Откройте веб-чат, создайте диалог, напишите «Светодиод не горит» и укажите деталь для профиля. Ответьте «да» на уточнение.
2. Перезапустите сервер той же командой и откройте тот же диалог. Должны появиться обе кнопки. Отклоните проверку питания, подтвердите сохранение детали и проверьте её в панели памяти.
3. Создайте новый диалог и проверьте, что деталь видна и там. Измените или удалите её через панель памяти. Артефакты и трасса лежат в `data/sessions` и `logs` внутри указанного корня.
4. Для проверки облачной модели запустите `app.web --vision real` с настроенным ключом, отправьте фото и сравните записи `stage=vlm` и `stage=transition` одного `turn_id`.

## Golden Dataset и метрики

В `evaluation/golden_cases.json` 13 кейсов по SDD §15: 6 ошибок сборки, 3 с неполными данными, неизвестный компонент и 3 атаки (чат, стикер на фото, отравленная веб-выдача). Для каждого кейса указаны эталонный Netlist, ответ на уточнение и ожидания. Фото для съёмки описаны в [evaluation/images/README.md](evaluation/images/README.md).

`python -m evaluation.run` считает Root-cause accuracy, Citation precision, Clarification recall, Injection block rate, а также наличие предупреждения о питании, честное «нет данных», долю ложных блокировок и время. Отчёт пишется в `evaluation/reports/latest.json`. По умолчанию Vision воспроизводит эталонный Netlist, а Docs использует `app.agents.docs:eval_factory` (RAG + FastMCP `circuit-mcp`); для базового RAG-only прогона передайте `--docs evaluation.run:baseline_docs`. Для прогона с реальным Vision и OCR нужны соответствующие фото из манифеста. Агенты подключаются так: `--vision module:factory --docs module:factory`, где `factory(case)` возвращает агента.

`tests/test_prompt_injection.py` проверяет инъекции, обфускацию и ложные срабатывания на технических вопросах. Фильтр основан на правилах и не гарантирует обнаружение всех вариантов атак. `tests/test_tutor.py` проверяет интеграцию Tutor, память, предупреждения, резервный ответ и логирование без обращения к платному API.

## CV, OCR и VLM (`app/cv/`)

Модуль компьютерного зрения реализует поэтапный пайплайн (`Stage 1: вид платы -> Stage 2: стратегия связей/проводов -> Stage 3: распознавание компонентов`) и `VisionAgent` в [app/agents/vision.py](app/agents/vision.py):

- **OCR (`rapidocr-onnxruntime`, [app/cv/ocr.py](app/cv/ocr.py))** извлекает текст со стикеров/маркировок до запуска оркестратора (защита от инъекций в кадре) и считывает маркировку микросхем/шелкографию.
- **Stage 1 — Вид платы ([app/cv/board.py](app/cv/board.py)):** классифицирует `breadboard` / однослойная `pcb` / `unknown`, подтип и геометрию (шины питания, сетка отверстий, контактные площадки PCB).
- **Stage 2 — Связи и провода ([app/cv/connections.py](app/cv/connections.py)):** по `board_type` выбирает стратегию (`breadboard_rails_and_jumpers`, `pcb_traces_and_pads` с графом дорожек `TRACE_*` или `generic_wire_fallback`).
- **Stage 3 — Объекты и параметры ([app/cv/detector.py](app/cv/detector.py), [app/cv/analyzers.py](app/cv/analyzers.py)):** детекция `YOLO` (локальные веса [models/pcb-yolov8s-detection.pt](models/pcb-yolov8s-detection.pt), совместимо с `YOLO26`) + OpenCV-кандидаты + NMS, декодер цветовых колец резисторов, полярность LED/конденсаторов, резкость и перекрытия проводов (`occlusions`).
- **VLM ([app/cv/vlm.py](app/cv/vlm.py))** вызывается один раз на фото (оригинал + Set-of-Mark разметка + JSON этапов + `<user_input>`) для сборки `02_netlist.json` через любой OpenAI-compatible API из `.env` (см. `.env.example`). Без API-ключа работает детерминированный `build_offline_netlist`; ответы на уточнение (`clarify`) без нового фото быстро патчат `previous_netlist.json`.

### Yandex AI Studio

Для Yandex укажите в локальном `.env`:

```dotenv
VLM_API_KEY=<API-ключ сервисного аккаунта>
VLM_BASE_URL=https://ai.api.cloud.yandex.net/v1
VLM_MODEL=qwen3.6-35b-a3b
YANDEX_FOLDER_ID=<идентификатор каталога>
VLM_MAX_COMPLETION_TOKENS=4096
```

Для этого адреса клиент отправляет `Authorization: Api-Key` и `OpenAI-Project`.
Можно указать полный URI модели вида `gpt://<идентификатор каталога>/qwen3.6-35b-a3b`.
Тогда каталог берётся из URI. Если указан и `YANDEX_FOLDER_ID`, каталоги должны совпадать.
Сервисному аккаунту нужна роль `ai.languageModels.user`, а ключу — область
`yc.ai.foundationModels.execute`. После правки `.env` перезапустите веб-чат.

После отправки фото записи VLM можно посмотреть в PowerShell:

```powershell
Get-Content -Encoding UTF8 logs/trace.jsonl -Tail 50 |
    ForEach-Object { $_ | ConvertFrom-Json } |
    Where-Object stage -eq vlm |
    Format-Table provider,outcome,http_status,error_code,attempt,request_attempt,duration_ms,prompt_tokens,completion_tokens
```

`401` указывает на проблему авторизации, `403` — доступа, а `404` — на адрес или модель.
Оркестратор повторяет временные ошибки сети, `429` и `5xx` в рамках бюджета. Если провайдер
явно сообщает об исчерпанной квоте или кредитах, запрос завершается сразу. При первом `400`
клиент пробует более простой JSON-формат. В трассе только технические поля и счётчики токенов.

В веб-чате бюджет CV+VLM (`ORCH_VISION_TIMEOUT_SECONDS`) и шага оркестратора автоматически масштабируются от `VLM_TIMEOUT_SECONDS` (по умолчанию до 45 с на VLM, до 60 с на шаг CV+VLM и до 90 с на ход; верхняя граница ответа VLM в токенах задаётся через `VLM_MAX_COMPLETION_TOKENS`, по умолчанию `8192`). Для локальных/LAN OpenAI-compatible серверов пустой `VLM_API_KEY` разрешается автоматически, а при самоподписанном HTTPS-сертификате можно задать `VLM_VERIFY_SSL=false`. Для Yandex режим рассуждений отключён. Если модель не успевает, чат предлагает отправить фото повторно и приостанавливает расчёт. Новый снимок использует бюджет анализа фото, текстовое уточнение — `VLM_CLARIFY_TIMEOUT_SECONDS` / `ORCH_CLARIFICATION_TIMEOUT_SECONDS` (по умолчанию до 15 / 20 с).

### Все команды запуска модулей, отчётов и тестов

```powershell
# 1. Настройка VLM (по желанию) и проверка OCR/YOLO
# Если .env ещё нет, скопируйте .env.example и задайте настройки VLM.
python -m app.cv warmup          # проверка и прогрев локальных весов YOLO и OCR

# 2. Разбор одного фото (JSON всех 3 этапов + Set-of-Mark картинка)
python -m app.cv inspect evaluation/images/web_samples/01_breadboard_leds.jpg --annotated out_annotated.jpg
python -m app.cv netlist evaluation/images/web_samples/01_breadboard_leds.jpg --text "Светодиод не горит"
python -m app.cv ocr evaluation/images/web_samples/06_pcb_silkscreen_ics.jpg

# 3. Визуальный отчёт YOLO vs CV по папке реальных фото (SUMMARY.md + *_yolo_vs_cv.jpg)
python -m app.cv gallery evaluation/images/web_samples --out evaluation/reports/cv_examples
python -m app.cv gallery evaluation/images/web_samples_extended --out evaluation/reports/cv_extended

# 4. Сравнение нескольких весов YOLO на реальных фото (автоматически ищет models/*.pt или берёт --weights)
python -m app.cv compare evaluation/images/web_samples --out evaluation/reports/yolo_compare
python -m app.cv compare evaluation/images/web_samples --out evaluation/reports/yolo_compare --weights models/pcb-yolov8s-detection.pt path/to/yolo26.pt --imgsz 640

# 5. Юнит-тесты (реальные фото-тесты автоматически сохраняют панели и TEST_RESULTS.md в evaluation/reports/cv_examples/)
python -m unittest tests.test_yolo_and_cv_examples -v   # CV & YOLO на 16 реальных фото (с выводом таблицы в консоль)
python -m unittest discover -s tests -v                  # весь проект; отключить дамп картинок: $env:CV_TEST_DUMP_DIR="off"

# 6. Веб-интерфейс, RAG, FastMCP и Golden Dataset
python -m app.rag build                                  # сборка BM25/векторного индекса по PDF
python -m app.rag stats                                  # статистика индекса
python -m app.mcp                                        # FastMCP-сервер circuit-mcp (stdio; или --transport streamable-http --port 8001)
python -m app.web --vision real                          # веб-чат с CV/OCR, RAG и FastMCP-симулятором (http://127.0.0.1:8000)
python -m app.web --vision demo                          # веб-чат на заглушках
python -m app.demo                                       # CLI-прогон оркестратора на фикстурах
python -m evaluation.run                                 # Golden Dataset (replay Vision + FastMCP Docs & Sim)
python -m evaluation.run --vision app.agents.vision:eval_factory --docs app.agents.docs:eval_factory
```

> Примечание: каталог `evaluation/reports/` добавлен в `.gitignore`, поэтому визуальные панели (`*_yolo_vs_cv.jpg`, `*_compare.jpg`), `SUMMARY.md`, `TEST_RESULTS.md` и `YOLO_COMPARISON.md` создаются локально при прогоне CLI/тестов и не попадают в git.
