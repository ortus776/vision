# PUBG Vision

Модульный C++20 / Python проект компьютерного зрения для PUBG: малонагруженный сбор игровых кадров под Windows (DXGI), 6-этапный пайплайн подготовки данных и полуавтоматической разметки (OpenAI API → X-AnyLabeling → YOLO) и real-time контур инференса с прозрачным оверлеем.

---

## Общий поток работы

```text
1. Сбор сырых кадров (C++ / Windows DXGI)         [src/]
      pubg_vision_app.exe --collect
               │
               ▼  data/raw/session_*/ (lossless PNG + frames.jsonl + events.jsonl)
2. Валидация и профилирование FPS (Python)        [tools/]
      validate_session.py / run_experiment.py + PresentMon
               │
               ▼
3. Подготовка и авторазметка (Python / OpenAI)    [tools/labeling/]
      downscale (1080p PNG) -> crop (640x640 PNG) -> deduplicate (pHash)
      -> filter_decision (Decisions API) -> label_responses (Responses / Batch API)
      -> ручная проверка в X-AnyLabeling (checked = true)
      -> export_yolo (групповой train/val split без утечки + data.yaml)
               │
               ▼  обученный детектор (ONNX / TensorRT — этап интеграции)
4. Real-time / Offline инференс + оверлей (C++)   [src/]
      pubg_vision_app.exe --live | --image | --replay | --inference-demo
```

---

## Структура проекта и документация по подсистемам

Каждая связная часть проекта документирована в своём `README.md`:

| Раздел | Подробная документация | Назначение |
| --- | --- | --- |
| [`src/`](src/) | [`src/README.md`](src/README.md) | C++20 приложение (`pubg_vision_core` + `pubg_vision_windows`): DXGI-захват, планировщик и писатель сессий, пре-/постпроцессинг, однослотовый асинхронный пайплайн инференса и прозрачный click-through оверлей. |
| [`tools/labeling/`](tools/labeling/) | [`tools/labeling/README.md`](tools/labeling/README.md) | 6-этапный пайплайн подготовки данных, фильтрации через OpenAI Decisions API, авторазметки через Responses/Batch API в X-AnyLabeling `.json` и экспорта в YOLO без утечки между сплитами. |
| [`tools/`](tools/) | [`tools/README.md`](tools/README.md) | Валидация целостности сессий (`validate_session.py`), сводки телеметрии (`summarize_collection.py`) и QPC-синхронизированные замеры просадки FPS через PresentMon (`run_experiment.py`, `analyze_experiment.py`). |
| [`tests/`](tests/) | [`tests/README.md`](tests/README.md) | C++ юнит-тесты, Python интеграционные тесты (CTest), ручные Windows smoke/benchmark утилиты и набор `pytest` для пайплайна разметки. |
| [`CMakeLists.txt`](CMakeLists.txt) | [`CMakePresets.json`](CMakePresets.json) | Конфигурация сборки C++20 (Visual Studio 2022 / MSVC x64 Release с `/W4 /O2 /arch:AVX2 /LTCG`). |

---

## Текущий статус

- **Готово и покрыто тестами:**
  - Захват центральной ROI через DXGI Desktop Duplication, Raw Input (`ЛКМ`, `F8`/`F9`), планировщик, неблокирующий `DatasetWriter`, встроенный быстрый PNG-энкодер и валидатор сессий.
  - Контур измерения влияния сборщика на игровой FPS через PresentMon + QPC.
  - Полный 6-этапный пайплайн `tools/labeling` (включая кэширование, checkpointing, Batch API, eval-метрики, HTML-галерею и QA-гейт экспорта в YOLO).
  - Real-time и offline архитектура инференса (`preprocess` → `Model` → `postprocess` → `WindowsOverlay`), проверенная на `MockModel`.
- **Следующий шаг:** обучить базовую модель YOLO на выгруженном датасете (`04_yolo_dataset/data.yaml`) и подключить реальный ONNX Runtime / TensorRT адаптер в [`src/app/inference_model.cpp`](src/app/inference_model.cpp).

---

## Быстрый старт

### Требования
- **Windows 10/11 x64**, Visual Studio 2022 (MSVC C++20) и CMake `>= 3.25`.
- **Python 3.12+** (для утилит в `tools/` хватает стандартной библиотеки; для `tools/labeling/` используется conda-окружение `cheat-labeling`, см. [`tools/labeling/CONDA_ENV.md`](tools/labeling/CONDA_ENV.md)).

### Сборка и проверка C++ части

```powershell
cmake --preset windows-msvc
cmake --build --preset windows-msvc-release
ctest --preset windows-msvc-release --output-on-failure
```

### Основные команды

```powershell
# Посмотреть доступные окна
.\build\windows-msvc\Release\pubg_vision_app.exe --list-windows

# Запустить сбор датасета (F8 — старт/пауза, F9 — стоп)
.\build\windows-msvc\Release\pubg_vision_app.exe --collect --window-title "PUBG"

# Проверить целостность собранной сессии
python tools/validate_session.py data/raw/session_...

# Прогнать пайплайн подготовки и авторазметки (в окружении cheat-labeling)
conda activate cheat-labeling
python -m tools.labeling.pipeline --skip-labeled-dir data/labeling/labeled_crops --generate-previews
pytest tools/labeling/tests -v

# Демонстрация инференс-пайплайна (MockModel, без доступа к рабочему столу)
.\build\windows-msvc\Release\pubg_vision_app.exe --inference-demo --demo-frames 10
```
