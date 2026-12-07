# Тестирование проекта (`tests/` и `tools/labeling/tests/`)

В проекте два автоматических контура тестирования (C++ / интеграционный через **CTest** и пайплайн разметки через **pytest**) плюс набор ручных утилит для проверки реального Windows-захвата, PresentMon и скорости кодирования PNG.

---

## Быстрый запуск всех автотестов

```powershell
# 1. C++ юнит-тесты + Python интеграционные тесты (7 таргетов CTest)
cmake --build --preset windows-msvc-release
ctest --preset windows-msvc-release --output-on-failure

# 2. Тесты пайплайна подготовки данных и авторазметки (41 тест pytest)
conda activate cheat-labeling
pytest tools/labeling/tests -v
```

---

## Уровни тестов

### 1. C++ юнит-тесты (`tests/unit/`)

Линкуются напрямую с платформонезависимым `pubg_vision_core` (быстрые, без доступа к рабочему столу и сети):

| Файл | Таргет CTest | Что проверяет |
| --- | --- | --- |
| [`unit/core_tests.cpp`](unit/core_tests.cpp) | `pubg_vision_unit_tests` | Парсер CLI-аргументов (`AppConfig`), геометрия (`Size`/`Rect`, центральная ROI), JSON-экранирование, `BufferPool`, `LeftButtonEdge`. |
| [`unit/collection_tests.cpp`](unit/collection_tests.cpp) | `pubg_vision_collection_tests` | Логика `CaptureScheduler` (burst 0/100/200 мс, periodic timer, merge window, lateness, overflow, cancel), `CollectionState`, `DatasetWriter`, `TraceWriter` и встроенный `encode_png_stored`. |
| [`unit/inference_tests.cpp`](unit/inference_tests.cpp) | `pubg_vision_inference_tests` | `preprocess::prepare` (letterbox + 1:1 fast-path), `postprocess::decode` (confidence, class-aware NMS до клиппинга, inverse letterbox), `MockModel`, `inference::Pipeline` (замещение слота, `generation`/`revision`, TTL, `std::stop_token` отмена) и `render::rasterize_into` с dirty-rects. |

### 2. Интеграционные тесты (`tests/integration/`)

Запускаются через CTest с использованием системного Python 3:

| Файл | Таргет CTest | Что проверяет |
| --- | --- | --- |
| [`integration/experiment_analysis_test.py`](integration/experiment_analysis_test.py) | `pubg_vision_experiment_analysis` | Выравнивание QPC-спанов, расчёт FPS / P95 / P99 / 1% low и сравнение запусков в [`../tools/analyze_experiment.py`](../tools/analyze_experiment.py). |
| [`integration/session_validation_test.py`](integration/session_validation_test.py) | `pubg_vision_session_validation` | Проверка валидных и намеренно повреждённых сессий v1/v2 в [`../tools/validate_session.py`](../tools/validate_session.py). |
| [`integration/collection_session_test.py`](integration/collection_session_test.py) + [`collection_session_fixture.cpp`](integration/collection_session_fixture.cpp) | `pubg_vision_collection_session_validation` | Сквозная генерация реальной сессии через C++ `DatasetWriter` (Windows) и прогон через `validate_session.py` + `summarize_collection.py`. |
| [`integration/inference_demo_test.py`](integration/inference_demo_test.py) | `pubg_vision_inference_demo_validation` | Запуск `pubg_vision_app.exe --inference-demo` и `--image`/`--replay`, проверка выходных PNG и `detections.jsonl`. |

### 3. Ручные smoke- и benchmark-утилиты (`tests/manual/`, Windows)

Не входят в автоматический CTest, так как требуют активного рабочего стола, реального D3D11/DXGI или замера времени:

| Файл | Бинарь / команда | Назначение |
| --- | --- | --- |
| [`manual/capture_smoke.cpp`](manual/capture_smoke.cpp) | `pubg_vision_capture_smoke.exe` | Проверка реального DXGI-захвата на живом окне Windows. |
| [`manual/collect_smoke.cpp`](manual/collect_smoke.cpp) | `pubg_vision_collect_smoke.exe` | Ручной smoke-прогон цикла сбора сессии. |
| [`manual/png_benchmark.cpp`](manual/png_benchmark.cpp) | `pubg_vision_png_benchmark.exe` | Бенчмарк времени кодирования и CPU-затрат для WIC PNG (обычный / no-filter) vs встроенный `encode_png_stored`. |
| [`manual/presentmon_target.cpp`](manual/presentmon_target.cpp) | `pubg_vision_presentmon_target.exe` | Лёгкое D3D11-окно со swap chain для тестирования PresentMon без запуска игры. |
| [`manual/experiment_smoke.py`](manual/experiment_smoke.py) | `python tests/manual/experiment_smoke.py` | End-to-end smoke PresentMon + `presentmon_target` + сборщик (пауза `F8`, ранний стоп `F9`, анализ результатов). |

### 4. Тесты пайплайна разметки (`tools/labeling/tests/`)

Покрывают все 6 этапов, оркестратор, общие локальные и OpenAI-утилиты (с mock-клиентами OpenAI, без сетевых запросов):
- `test_downscale.py`, `test_crop.py`, `test_deduplicate.py` — локальные этапы 1–3;
- `test_filter_decision.py` — Decisions API, checkpointing, инвалидация кэша, офлайн-перемаршрутизация, HTML-галерея, eval;
- `test_label_responses.py` — Responses API, пост-обработка боксов, Batch API (шардинг и импорт), eval IoU@0.50/0.75;
- `test_export_yolo.py` — QA-гейт `checked == true`, `--label-map`, групповой train/val split без утечки;
- `test_pipeline.py` — сквозной прогон оркестратора `pipeline.py`;
- `test_common_and_cli.py` — `common.py`, `openai_utils.py` и маппинг CLI → Config во всех 7 точках входа.
