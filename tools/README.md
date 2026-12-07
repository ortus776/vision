# Инструменты валидации, замеров производительности и разметки (`tools/`)

Каталог содержит две группы Python/PowerShell-инструментов:
1. **Валидация и профилирование C++ сборщика** (в корне `tools/` — описаны ниже).
2. **6-этапный пайплайн подготовки данных, авторазметки OpenAI и экспорта YOLO** — см. отдельный [tools/labeling/README.md](labeling/README.md).

---

## Состав утилит в `tools/`

| Файл | Назначение |
| --- | --- |
| [`validate_session.py`](validate_session.py) | Read-only проверка целостности сессии сборщика (схемы v1 и v2): JSON/JSONL, уникальность `frame_id` и `event_id`, соответствие файлов на диске, заголовки и CRC PNG. |
| [`png_checks.py`](png_checks.py) | Чисто-Python разбор и проверка PNG-файлов (`IHDR`, `IDAT`, `IEND`, CRC32, лимит пикселей), используется валидатором и тестами без сторонних зависимостей. |
| [`summarize_collection.py`](summarize_collection.py) | Выгрузка сводной CSV-таблицы внутренней телеметрии сборщика (`collection_performance` из `events.jsonl`) по одной сессии или дереву папок. |
| [`run_experiment.py`](run_experiment.py) | Запуск контролируемого эксперимента измерения влияния сборщика на FPS игры через **PresentMon 2.6.0** с общими целыми QPC-метками. |
| [`analyze_experiment.py`](analyze_experiment.py) | Выравнивание игровых кадров PresentMon (`CPUStartQPC`) и QPC-спанов сборщика (`collector_trace.jsonl`), расчёт FPS / P95 / P99 / 1% low и сравнение запусков. |
| [`install_presentmon.py`](install_presentmon.py) | Автозагрузка официального переносимого `PresentMon-2.6.0-x64.exe` в `build/tools/presentmon/` с проверкой SHA-256 (без установки служб/драйверов). |
| [`run_collection_test.ps1`](run_collection_test.ps1) / [`test_collector.cmd`](test_collector.cmd) | Интерактивный и скриптовый PowerShell/CMD-лаунчер для `run_experiment.py`. |
| [`labeling/`](labeling/README.md) | Модульный пайплайн `downscale → crop → deduplicate → filter_decision → label_responses → export_yolo`. |

Все скрипты в корне `tools/` используют только стандартную библиотеку Python 3 (conda-окружение `cheat-labeling` требуется только для `tools/labeling/`).

---

## Проверка целостности сессий и телеметрии

```powershell
# Проверить одну сессию сборщика (код возврата 0 = без нарушений)
python tools/validate_session.py data/raw/session_...

# Сводка внутренней телеметрии сборщика (время acquire/map/copy/png, очередь, пропуски) в CSV
python tools/summarize_collection.py data/raw
```

`summarize_collection.py` показывает внутренние тайминги самого сборщика, а **не** FPS игры — для оценки реальной просадки FPS в игре используйте контур экспериментов PresentMon ниже.

---

## Эксперименты производительности (PresentMon + QPC)

[`run_experiment.py`](run_experiment.py#L80) запускает PresentMon для PID окна игры и (кроме `baseline`) сборщик `pubg_vision_app.exe --collect --start-active --trace-frames` с выбранным вариантом.

Поддерживаемые варианты ([`VARIANTS`](run_experiment.py#L16)):
- `baseline` — только PresentMon, без сборщика;
- `legacy`, `balanced`, `held`, `png-none`, `png-store` — режимы захвата и кодирования PNG (подробнее в [`../src/README.md`](../src/README.md));
- `capture-only`, `input-only` — диагностика влияния DXGI/ввода без записи PNG.

### Типовой запуск и сравнение

```powershell
# Сборка оптимизированного Release-бинаря
cmake --build --preset windows-msvc-release

# Серия замеров на одной сцене и одинаковом паттерне кликов (по умолчанию 90 с, warmup 5 с)
.\tools\test_collector.cmd -Variant baseline  -WindowTitle "PUBG: BATTLEGROUNDS" -Seconds 90
.\tools\test_collector.cmd -Variant held      -WindowTitle "PUBG: BATTLEGROUNDS" -Seconds 90
.\tools\test_collector.cmd -Variant png-store -WindowTitle "PUBG: BATTLEGROUNDS" -Seconds 90

# Или интерактивное меню выбора варианта (двойной клик по tools/test_collector.cmd)
.\tools\test_collector.cmd

# Сравнительная таблица comparison.csv по всем запускам
python tools/analyze_experiment.py --compare data/performance

# Повторный разбор одного запуска
python tools/analyze_experiment.py data/performance/png-store/run_...
```

> Если PresentMon в логе сообщает `Access denied`, запускайте терминал от имени администратора (скрипт сам права не повышает).

### Артефакты запуска (`data/performance/<variant>/run_<UTC>_<id>/`)

| Файл | Содержимое |
| --- | --- |
| `run.json` | Параметры запуска, PID, окно, QPC-частота, границы замера, SHA-256 бинаря и коды завершения. |
| `game_frames.csv` | Исходный CSV PresentMon по каждому игровому кадру. |
| `aligned_frames.csv` | Каждый игровой кадр (интервал между соседними `CPUStartQPC` основной swap chain), состояние сбора и пересечения со стадиями `prepare/capture/acquire/map/copy/png/publish/writer_queue`. |
| `timeline.csv` | Агрегация FPS, P95/P99 и пересечений по секундным интервалам активного окна. |
| `summary.json`, `summary.csv` | Средний FPS, `mean_ms`, P95, P99, 1% low FPS, доля кадров `>16.67 мс` и `>33.33 мс`, сравнение кадров с пересечениями и без. |
| `collector/session_*/` | Артефакты сессии сборщика (`images/`, `frames.jsonl`, `events.jsonl`, `collector_trace.jsonl`). |
| `presentmon.*.log`, `collector.log`, `run_trace.jsonl` | Диагностические логи процессов и фокуса окна. |

При анализе ([`analyze`](analyze_experiment.py#L144)) первые `warmup_seconds` (по умолчанию 5 с), паузы `F8`, потеря фокуса и финальный слив очереди исключаются из основного окна замера, но сохраняются в `aligned_frames.csv`.
