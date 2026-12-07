# Пайплайн подготовки данных и авторазметки (`tools/labeling`)

Модульный 6-этапный пайплайн для превращения сырых кадров PUBG в отфильтрованные кропы в формате **lossless PNG**, предразметку **X-AnyLabeling `.json`** через OpenAI Decisions API / Responses API и готовый обучающий датасет **YOLO** без утечки кадров между `train` и `val`.

---

## Архитектура и поток данных

```text
data/labeling/raw/                 (сырые кадры .jpg/.png)
        │
        ▼  Этап 1: downscale       [stages/downscale.py]
data/labeling/pipeline/01_downscaled/   (16:9, >720p, даунскейл до 1080p PNG)
        │
        ▼  Этап 2: crop            [stages/crop.py]
data/labeling/pipeline/02_crops/        (центральный кроп 640×640 PNG)
        │
        ▼  Этап 3: deduplicate*    [stages/deduplicate.py]   (*опциональный)
  ├── 02_crops/                         (уникальные кропы)
  └── 02_duplicates/                    (перенесённые дубликаты)
        │
        ▼  Этап 4: filter_decision [stages/filter_decision.py]
  ├── 03_filtered/keep/                 (positive + доля чистых hard_negative)
  ├── 03_filtered/discard_low_prob/     (отсеянные пустые кадры)
  ├── 03_filtered/discard_unusable/     (меню, карта, инвентарь, сильный blur)
  └── 03_filtered/decisions.jsonl       (кэш вероятностей + checkpointing)
        │
        ▼  Этап 5: label_responses [stages/label_responses.py]
data/labeling/pipeline/03_filtered/keep/*.json   (разметка X-AnyLabeling 2.5.4)
        │
        ▼  Ручная проверка в X-AnyLabeling (checked = true)
        ▼  Этап 6: export_yolo     [stages/export_yolo.py]
data/labeling/pipeline/04_yolo_dataset/ (images/labels train+val, data.yaml)
```

Все этапы можно запускать как целиком через оркестратор [pipeline.py](pipeline.py), так и по отдельности через `python -m tools.labeling.stages.<stage>`. Каждый этап сохраняет JSON-отчёт и опциональные визуальные превью (`previews/`).

---

## Структура модулей

| Файл | Назначение |
| --- | --- |
| [pipeline.py](pipeline.py) | Оркестратор: [`PipelineConfig`](pipeline.py#L36), валидация/порядок этапов [`resolve_stages`](pipeline.py#L86), проверка ошибок [`pipeline_has_errors`](pipeline.py#L98), сквозной запуск [`run_pipeline`](pipeline.py#L109) и сводный `pipeline_report.json`. |
| [common.py](common.py) | Общие локальные утилиты (без зависимости от `openai`): `.env` ([`load_env`](common.py#L40)), CLI→Config ([`config_from_args`](common.py#L53)), классы ([`normalize_classes`](common.py#L60)), поиск/дедуп файлов и размеченных `stem` ([`list_images`](common.py#L68), [`find_annotations`](common.py#L79), [`collect_labeled_stems`](common.py#L84), [`dedupe_image_stems`](common.py#L91)), EXIF-safe размер/RGB ([`read_image_size`](common.py#L113), [`open_rgb_image`](common.py#L119)), атомарная запись PNG/текста/JSON/JSONL ([`atomic_write_path`](common.py#L127), [`save_png`](common.py#L140), [`write_text_atomic`](common.py#L146), [`write_json_atomic`](common.py#L152), [`write_jsonl_atomic`](common.py#L157)), checkpoint ([`append_jsonl_record`](common.py#L165)), data URI ([`encode_image_data_uri`](common.py#L179)), хэши ([`sha256_file`](common.py#L190), [`sha256_json`](common.py#L199)), парсер прямоугольников и метрики ([`normalize_shape_box`](common.py#L205), [`binary_prf`](common.py#L215)), превью matplotlib ([`preview_figure`](common.py#L224)) и перенос с аннотациями ([`transfer_file_with_annotations`](common.py#L257)). |
| [openai_utils.py](openai_utils.py) | Общие async-утилиты OpenAI для этапов 4 и 5: проверка ретраибельных ошибок ([`is_retryable`](openai_utils.py#L20)), ретраи с backoff и `Retry-After` ([`call_with_retries`](openai_utils.py#L38)), жизненный цикл `AsyncOpenAI` ([`managed_openai_client`](openai_utils.py#L63)), учёт токенов ([`accumulate_usage`](openai_utils.py#L84)) и прогрев кэша + ограниченный параллелизм ([`run_concurrent_with_warmup`](openai_utils.py#L103)). |
| [stages/downscale.py](stages/downscale.py) | Этап 1: фильтрация по соотношению сторон/высоте и даунскейл до 1080p PNG. |
| [stages/crop.py](stages/crop.py) | Этап 2: вырезание центрального кропа заданного размера в lossless PNG. |
| [stages/deduplicate.py](stages/deduplicate.py) | Этап 3: жадная нетранзитивная дедупликация по перцептивному хэшу. |
| [stages/filter_decision.py](stages/filter_decision.py) | Этап 4: двухпредикатная фильтрация через OpenAI Decisions API, checkpointing, кэш, маршрутизация, HTML-галерея и калибровка порогов. |
| [stages/label_responses.py](stages/label_responses.py) | Этап 5: авторазметка боксов через OpenAI Responses API (Structured Outputs) в формат X-AnyLabeling `.json`, оценка IoU/F1, шардированный экспорт и импорт Batch API. |
| [stages/export_yolo.py](stages/export_yolo.py) | Этап 6: QA-гейт (`checked == true`, отсев `failed`), нормализация классов (`--label-map`), групповой train/val split без утечки и экспорт в YOLO (`data.yaml`). |
| [rules/labeling_rules.md](rules/labeling_rules.md) | Единый регламент разметки (классы, геометрия рамок, пограничные ситуации, критерии брака); подаётся в `instructions` этапа 5. |
| [tests/](tests/) | Автотесты `pytest` для всех этапов и оркестратора (с mock-клиентами OpenAI). |

---

## Как работает каждый этап

### Этап 1 — Даунскейл до 1080p ([stages/downscale.py](stages/downscale.py))

1. [`run_downscale`](stages/downscale.py#L140) сканирует входную папку, учитывая EXIF-ориентацию через [`read_image_size`](common.py#L113) (повороты 90°/270° меняют местами `width`/`height`).
2. [`evaluate_frame_eligibility`](stages/downscale.py#L85) проверяет:
   - соотношение сторон `16:9 ± 0.01`;
   - высоту `>= 721 px` (отсеивает 720p и ниже);
   - достаточность итогового размера под будущий кроп (`min_scaled_width × min_scaled_height`).
3. [`calc_scaled_size`](stages/downscale.py#L78) и [`downscale_image`](stages/downscale.py#L115) уменьшают кадры выше `target_height` (1080) фильтром `LANCZOS` без апскейла и искажения пропорций.
4. Сохранение идёт параллельно в `ThreadPoolExecutor` через атомарный [`save_png`](common.py#L140). Уже существующие `.png` пропускаются без `--overwrite`. Папка `01_downscaled/` сохраняется для переиспользования с другими размерами кропа.

### Этап 2 — Центральный кроп ([stages/crop.py](stages/crop.py))

1. [`compute_center_crop_box`](stages/crop.py#L60) вычисляет центральный прямоугольник `(left, top, right, bottom)` (по умолчанию `640×640`, для 1920×1080 это `(640, 220, 1280, 860)`).
2. [`center_crop_image`](stages/crop.py#L76) и [`run_crop`](stages/crop.py#L108) параллельно вырезают кропы, сохраняют их в lossless PNG и сверяют фактический размер всех сохранённых файлов (`verified_bad_size`). Если существующий кроп имеет размер от другого `--crop-size`, он автоматически перегенерируется (без смешивания размеров). Коллизии `stem` (`a.jpg` + `a.png`) отсеиваются до запуска пула потоков через [`dedupe_image_stems`](common.py#L91). Кадры меньше кропа корректно пропускаются (`skipped_too_small`).

### Этап 3 (опциональный) — Дедупликация ([stages/deduplicate.py](stages/deduplicate.py))

1. [`compute_image_records`](stages/deduplicate.py#L106) считает перцептивный хэш (`phash`/`dhash`/`ahash`/`whash`, по умолчанию `phash`, `hash_size=8` → 64 бита) и проверяет наличие соседних файлов разметки через [`find_annotations`](common.py#L79).
2. [`find_duplicate_pairs`](stages/deduplicate.py#L140) сортирует кадры по приоритету сохранения: **с разметкой → больше пикселей → больше размер файла → имя**, затем батчами считает матрицу расстояний Хэмминга через `numpy` и жадно помечает дубликаты в пределах `max_hamming_dist` **без транзитивного склеивания** (если `A~B` и `B~C`, но `A≁C`, удалённый `B` не тянет за собой `C`).
3. [`run_deduplicate`](stages/deduplicate.py#L216) по умолчанию защищает уже размеченные дубликаты (`include_annotated=False`). Режим `--action dry_run` с `--preview` позволяет заранее проверить пограничные пары.

### Этап 4 — Фильтрация через OpenAI Decisions API ([stages/filter_decision.py](stages/filter_decision.py))

1. **Один запрос — два предиката:** [`build_decision_input`](stages/filter_decision.py#L233) и [`build_decision_questions`](stages/filter_decision.py#L254) отправляют в `POST /v1/decisions` (по умолчанию `gpt-6-luna`, `detail="high"`) два предиката за один вызов:
   - `has_player` — вероятность наличия живого игрока (кроме своего персонажа/трупов/4–5 px пятен);
   - `is_unusable` — вероятность **технического брака** (меню, инвентарь, карта, экран загрузки, чёрный/битый кадр, сильный motion blur); неоднозначные дальние силуэты намеренно остаются на более сильный Этап 5.
2. **Асинхронность, ретраи и checkpointing:** [`run_filter_decision_async`](stages/filter_decision.py#L678) использует общие [`managed_openai_client`](openai_utils.py#L63), [`run_concurrent_with_warmup`](openai_utils.py#L103) (прогрев на первом кадре + семафор `--concurrency`) и [`call_with_retries`](openai_utils.py#L38) с учётом `Retry-After`. Каждый успешный ответ **сразу дозаписывается** в `decisions.jsonl` через [`append_jsonl_record`](common.py#L165) (при `Ctrl+C` или сбое оплаченные ответы не теряются). В конце журнал атомарно компактируется с **объединением** ранее сохранённых записей (повторные запуски с `--limit` не затирают старый кэш).
3. **Инвалидация кэша:** в каждой записи [`DecisionRecord`](stages/filter_decision.py#L126) сохраняются [`decision_config_hash`](stages/filter_decision.py#L170) (хэш модели, `detail` и текстов предикатов) и `file_sha256` изображения. Попадание в кэш при онлайн-запуске засчитывается ([`_is_valid_cached_row`](stages/filter_decision.py#L183)), только если совпадают оба хэша и нет ошибок/`refusal`.
4. **Маршрутизация ([`assign_routes`](stages/filter_decision.py#L285), [`_apply_routes`](stages/filter_decision.py#L600)):**
   - ошибка API или `refusal` по `has_player` / `is_unusable` → `error` (файл остаётся на месте);
   - `is_unusable >= max_unusable_prob` (по умолчанию `0.50`) → `discard_unusable/`;
   - `has_player >= min_player_prob` (по умолчанию `0.30`) → `keep/` (`positive`);
   - остальные чистые пустые кадры → доля `--keep-empty-ratio` (по умолчанию `0.10` в режиме `--keep-empty-mode of_kept` — то есть ~10% от итоговых оставленных кадров, согласно регламенту 5–15%; стратегия `hardest` берёт наибольшие `has_player_prob` ниже порога) остаётся в `keep/` (`hard_negative`), остальное уходит в `discard_low_prob/`.
5. **Офлайн-перемаршрутизация (`--from-decisions`):** при повторном подборе порогов без API-вызовов, если `input_dir` уже пуст после предыдущего `--action move`, [`_resolve_from_decisions_images`](stages/filter_decision.py#L214) автоматически находит кадры по записанным `destination_path`/`source_path` и папкам `keep/`, `discard_low_prob/`, `discard_unusable/`.
6. **Диагностика и калибровка:** [`render_html_report`](stages/filter_decision.py#L466) строит автономную интерактивную HTML-галерею с фильтрами и корректным наложением GT-боксов на любых пропорциях кропа; [`evaluate_against_labeled_dir`](stages/filter_decision.py#L811) прогоняет sweep по `min_player_prob` и `max_unusable_prob` против готовых X-AnyLabeling `.json` (с fallback-матчингом по `stem` для `.jpg`/`.png`).

### Этап 5 — Авторазметка через OpenAI Responses API ([stages/label_responses.py](stages/label_responses.py))

1. **Строгая схема и Prompt Cache:** [`build_schema`](stages/label_responses.py#L98) динамически строит Pydantic-схему (`FrameAnnotation`: `discard_frame`, `discard_reason`, `boxes[{label, x_min, y_min, x_max, y_max}]` с `extra="forbid"` и `Literal` по `--classes`). [`build_instructions`](stages/label_responses.py#L133) очищает [rules/labeling_rules.md](rules/labeling_rules.md) от служебного раздела горячих клавиш ([`strip_non_labeling_sections`](stages/label_responses.py#L127)) для статического префикса Prompt Cache. В [`run_label_responses_async`](stages/label_responses.py#L528) первый кадр прогревает кэш через [`run_concurrent_with_warmup`](openai_utils.py#L103), затем запускается параллельный пул (`--concurrency`); при пустой очереди (`pending == []`) API-клиент не инициализируется.
2. **Ретраи, детализация и резюмируемость:** [`_request_annotation`](stages/label_responses.py#L270) вызывает `client.responses.parse(...)` через [`call_with_retries`](openai_utils.py#L38) (по умолчанию `gpt-6.1-terra`, `reasoning="medium"`, `--detail high|original|auto|low`). Кадры с существующим `.json` (или из `--skip-labeled-dir`) пропускаются без `--overwrite`; каждый готовый `.json` пишется атомарно сразу после ответа.
3. **Конвертация в X-AnyLabeling ([`to_x_anylabeling_json`](stages/label_responses.py#L182)):** нормализованные координаты `0..1000` переводятся в пиксели с клампингом к `[0, W] × [0, H]` и нормализацией `min/max`, рамки меньше `--min-box-px` (по умолчанию `2 px`) и дубликаты одного класса с `IoU >= --dedup-iou` (`0.85`) отбрасываются. В `flags` записывается provenance (`auto_labeled`, `model`, `reasoning`, `detail`, для батча — `batch: true`). При `discard_frame=true` выставляется `checked: "failed"`, `shapes: []` и причина в `description`.
4. **Оценка качества и OpenAI Batch API (-50% стоимости):**
   - [`evaluate_against_labeled_dir`](stages/label_responses.py#L660) (`--eval-labeled-dir`) считает Precision / Recall / F1 / mean IoU на порогах `IoU >= 0.50` и `0.75`, а также confusion matrix по `discard_frame`.
   - Экспорт [`write_batch_jsonl`](stages/label_responses.py#L357) (`--dry-run-batch`) атомарно формирует `.jsonl` для `/v1/responses` и автоматически разбивает его на шарды меньше `--batch-max-mb` (по умолчанию `150` MiB, с запасом под лимит 200 MB OpenAI Batch API).
   - Импорт [`import_batch_results`](stages/label_responses.py#L450) (`--import-batch-results`) разбирает скачанные `batch_output*.jsonl` обратно в X-AnyLabeling `.json` с валидацией схемы, пост-обработкой рамок, подсчётом токенов и генерацией превью.

### Этап 6 — QA-гейт и экспорт в YOLO ([stages/export_yolo.py](stages/export_yolo.py))

1. **Гейт качества и объединение папок ([`run_export_yolo`](stages/export_yolo.py#L211)):** принимает один или несколько каталогов (`--input-dirs`), дедуплицирует по `stem`, отсеивает `checked == "failed"` и по умолчанию экспортирует только проверенные глазами кадры (`checked == true`, согласно [rules/labeling_rules.md](rules/labeling_rules.md#L50); для экспериментов предусмотрен явный `--allow-unchecked`).
2. **Нормализация классов и валидация ([`convert_shapes_to_yolo`](stages/export_yolo.py#L105)):** переводит алиасы из `--label-map` (например, `person=player friend=player enemy=player`), отклоняет неизвестные классы (`invalid_annotations`), нормализует координаты в формат YOLO `class cx cy w h` и пишет пустые `.txt` для валидных фоновых кадров.
3. **Групповой split без утечки ([`infer_group_key`](stages/export_yolo.py#L78), [`assign_group_splits`](stages/export_yolo.py#L150)):** объединяет кадры из одной игровой сессии/ролика (`session_<id>`, `*_mp4-<n>`, часовые бакеты Steam `578080_YYYYMMDDHH...`, 10-минутные бакеты `pubg_<ns>`, нумерованные серии) так, чтобы ни одна группа не попадала одновременно в `train` и `val`. Формирует `images/{train,val}`, `labels/{train,val}`, `data.yaml` и `export_report.json`.

---

## Окружение и ключ API

Conda-окружение зафиксировано в [CONDA_ENV.md](CONDA_ENV.md) (`cheat-labeling`, Python 3.12), зависимости — в [requirements.txt](requirements.txt).

```powershell
conda activate cheat-labeling
```

Ключ `OPENAI_API_KEY` подхватывается автоматически через [`load_env`](common.py#L40) из `tools/labeling/.env` (игнорируется `.gitignore`) или переменной окружения. Все команды ниже запускаются из корня репозитория.

---

## Примеры запуска

### Полный или частичный прогон через оркестратор

```powershell
# Полный пайплайн с пропуском уже размеченных кадров из data/labeling/labeled_crops
python -m tools.labeling.pipeline --skip-labeled-dir data/labeling/labeled_crops --generate-previews

# Без дедупликации
python -m tools.labeling.pipeline --skip-dedup --skip-labeled-dir data/labeling/labeled_crops

# Быстрая проверка на первых 20 кадрах с кропом 800x800
python -m tools.labeling.pipeline --limit 20 --crop-size 800 --generate-previews

# Только локальная предобработка (без вызовов OpenAI API)
python -m tools.labeling.pipeline --stages downscale crop deduplicate --generate-previews
```

### Запуск отдельных этапов

```powershell
# Этап 1: даунскейл до 1080p PNG
python -m tools.labeling.stages.downscale `
  --input-dir data/labeling/raw `
  --output-dir data/labeling/pipeline/01_downscaled `
  --preview data/labeling/pipeline/previews/downscale.png

# Этап 2: центральный кроп 640x640
python -m tools.labeling.stages.crop `
  --input-dir data/labeling/pipeline/01_downscaled `
  --output-dir data/labeling/pipeline/02_crops `
  --crop-size 640 `
  --preview data/labeling/pipeline/previews/crop.png

# Этап 3: проверка дубликатов (dry-run -> move)
python -m tools.labeling.stages.deduplicate `
  --input-dir data/labeling/pipeline/02_crops `
  --duplicates-dir data/labeling/pipeline/02_duplicates `
  --max-hamming-dist 4 `
  --action dry_run `
  --preview data/labeling/pipeline/previews/dedup_borderline.png

# Этап 4: Decisions API фильтр + HTML-отчёт
python -m tools.labeling.stages.filter_decision `
  --input-dir data/labeling/pipeline/02_crops `
  --min-player-prob 0.30 `
  --max-unusable-prob 0.50 `
  --keep-empty-ratio 0.10 `
  --preview data/labeling/pipeline/previews/decisions.png `
  --html-report data/labeling/pipeline/previews/decisions_inspect.html

# Этап 4: офлайн-перемаршрутизация с новым порогом ($0, работает даже после --action move)
python -m tools.labeling.stages.filter_decision `
  --input-dir data/labeling/pipeline/02_crops `
  --from-decisions data/labeling/pipeline/03_filtered/decisions.jsonl `
  --min-player-prob 0.25 `
  --action move

# Этап 4: калибровка порога на уже размеченных кропах (dry-run)
python -m tools.labeling.stages.filter_decision `
  --input-dir data/labeling/labeled_crops `
  --action dry_run `
  --limit 50 `
  --decisions-log data/labeling/pipeline/eval_50/decisions.jsonl `
  --eval-labeled-dir data/labeling/labeled_crops `
  --eval-output data/labeling/pipeline/eval_50/eval_metrics.json

# Этап 5: авторазметка отобранных кропов + превью боксов
python -m tools.labeling.stages.label_responses `
  --images-dir data/labeling/pipeline/03_filtered/keep `
  --detail original `
  --limit 10 `
  --preview data/labeling/pipeline/previews/labeled_boxes.png

# Этап 5: бенчмарк качества разметки на 20 эталонных кадрах (сохранить в отдельную папку)
python -m tools.labeling.stages.label_responses `
  --images-dir data/labeling/labeled_crops `
  --output-dir data/labeling/pipeline/eval_label_20 `
  --limit 20 `
  --eval-labeled-dir data/labeling/labeled_crops `
  --eval-output data/labeling/pipeline/eval_label_20/eval_metrics.json

# Этап 5: экспорт шардов .jsonl для OpenAI Batch API (<150 MiB каждый)
python -m tools.labeling.stages.label_responses --dry-run-batch --batch-max-mb 150

# Этап 5: импорт скачанных результатов Batch API обратно в X-AnyLabeling .json
python -m tools.labeling.stages.label_responses `
  --images-dir data/labeling/pipeline/03_filtered/keep `
  --import-batch-results batch_output_part001.jsonl batch_output_part002.jsonl `
  --preview data/labeling/pipeline/previews/batch_labeled_boxes.png

# Этап 6: экспорт проверенных кадров в YOLO (с объединением labeled_crops и новых keep)
python -m tools.labeling.stages.export_yolo `
  --input-dirs data/labeling/labeled_crops data/labeling/pipeline/03_filtered/keep `
  --output-dir data/labeling/pipeline/04_yolo_dataset `
  --classes player `
  --label-map person=player friend=player enemy=player `
  --val-ratio 0.15
```

---

## Тесты

```powershell
pytest tools/labeling/tests -v
```
