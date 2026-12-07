# C++20 приложение: захват, сбор данных, инференс и оверлей (`src/`)

Модуль реализует исполняемый файл `pubg_vision_app` на базе двух статических библиотек (см. [`../CMakeLists.txt`](../CMakeLists.txt)):
- **`pubg_vision_core`** — платформонезависимое ядро: конфигурация, геометрия, пул буферов, планировщик сбора, запись датасета и встроенный PNG-энкодер, пре-/постпроцессинг, асинхронный пайплайн инференса и растеризация оверлея.
- **`pubg_vision_windows`** — слой Windows: выбор окна и DPI, DXGI Desktop Duplication, Raw Input / глобальные горячие клавиши, прозрачный click-through оверлей и оркестраторы режимов `--collect`, `--live`, `--image`/`--replay`.

---

## Карта директорий

| Директория | Ответственность |
| --- | --- |
| `app/` | Точка входа ([`main.cpp`](app/main.cpp)), режимы [`collect`](app/collect.cpp#L23), [`live`](app/live.cpp#L193), [`offline`](app/offline.cpp#L236), [`inference_demo`](app/inference_demo.cpp#L15) и фабрика моделей [`make_model`](app/inference_model.cpp#L7). |
| `config/` | Структура параметров [`AppConfig`](config/app_config.hpp#L16), парсер CLI [`parse_arguments`](config/app_config.cpp#L25) и справка [`help_text`](config/app_config.cpp#L185). |
| `core/` | Базовые примитивы: [`Size`](core/geometry.hpp#L9)/[`Rect`](core/geometry.hpp#L18), [`Frame`](core/frame.hpp#L8), [`BufferPool`](core/buffer_pool.hpp#L13), QPC-часы ([`performance_clock.hpp`](core/performance_clock.hpp)), сериализация JSON и атомарная работа с файлами. |
| `capture/` | Обёртка DXGI Desktop Duplication [`DesktopCapture`](capture/desktop_capture.hpp#L27) (PIMPL), чтение/запись PNG через WIC ([`encode_png`](capture/desktop_capture.hpp#L44), [`load_png`](capture/desktop_capture.hpp#L48)) и стаб для не-Windows. |
| `platform/windows/` | Per-monitor DPI awareness ([`set_per_monitor_dpi_awareness`](platform/windows/window_selection.hpp#L28)), выбор целевого окна по уникальной подстроке заголовка ([`find_unique_window`](platform/windows/window_selection.hpp#L31)) и конвертация UTF-8/UTF-16. |
| `input/` | Скрытое окно для Raw Input кликов ЛКМ и глобальных горячих клавиш `F8` (пауза/старт) и `F9` (стоп) — [`WindowsInput`](input/windows_input.hpp#L14), подавление дребезга фронта клика (`button_edge.hpp`). |
| `collection/` | Детерминированный планировщик запросов [`CaptureScheduler`](collection/capture_scheduler.hpp#L34) и конечный автомат состояний [`CollectionState`](collection/collection_state.hpp#L5). |
| `dataset/` | Асинхронный [`DatasetWriter`](dataset/dataset_writer.hpp#L23), встроенный несжатый PNG-энкодер [`encode_png_stored`](dataset/png_encoder.hpp#L11) (slice-by-8 / PCLMULQDQ CRC32) и неблокирующий [`TraceWriter`](dataset/trace_writer.hpp#L13). |
| `preprocess/` | Letterbox-ресайз, BGRA→RGB planar NCHW и нормализация `/ 255` в [`prepare`](preprocess/preprocessor.cpp#L42) (с fast-path 1:1 и AVX2-векторизацией). |
| `inference/` | Контракт [`Model`](inference/model.hpp#L48), [`ModelSpec`](inference/model.hpp#L16), [`PreparedInput`](inference/model.hpp#L35), тестовый [`MockModel`](inference/mock_model.hpp#L6) и однослотовый асинхронный [`Pipeline`](inference/pipeline.hpp#L36). |
| `postprocess/` | Фильтрация по `confidence`, class-aware NMS до клиппинга и обратный маппинг координат в ROI — [`decode`](postprocess/postprocessor.cpp#L28). |
| `render/` | Премультиплицированный BGRA-растеризатор с dirty-rects ([`rasterize_into`](render/raster.hpp#L10)) и прозрачный click-through оверлей [`WindowsOverlay`](render/windows_overlay.hpp#L8). |

---

## Режимы работы CLI

Все режимы запускаются через `build/windows-msvc/Release/pubg_vision_app.exe` (полный список флагов — `--help` / [`help_text`](config/app_config.cpp#L185)):

| Режим | Назначение | Пример команды |
| --- | --- | --- |
| `--list-windows` | Список видимых окон верхнего уровня и размеров клиентской области. | `pubg_vision_app.exe --list-windows` |
| `--capture-once` | Однократный захват центральной ROI выбранного окна в PNG. | `pubg_vision_app.exe --capture-once --window-title "PUBG"` |
| `--collect` | Сессия сбора датасета по кликам ЛКМ (серия `0, +100, +200 мс`) и периодическому таймеру (`5000 мс`). `F8` — старт/пауза, `F9` — стоп. | `pubg_vision_app.exe --collect --window-title "PUBG" --roi-width 640 --roi-height 640` |
| `--live` | Живой захват → инференс → прозрачный оверлей (`box` или `point`). `F8` — пауза, `F9` — стоп. | `pubg_vision_app.exe --live --window-title "PUBG" --synthetic-source --overlay-style box` |
| `--image` / `--replay` | Офлайн-инференс одного PNG или всей сессии `frames.jsonl` → `detections.jsonl`. | `pubg_vision_app.exe --replay data/raw/session_... --output build/results` |
| `--inference-demo` | Рендер mock-детекций на синтетических кадрах в PNG без доступа к рабочему столу. | `pubg_vision_app.exe --inference-demo --demo-frames 10` |

---

## Как работает подсистема захвата и сбора данных

```text
WindowsInput (Raw Input ЛКМ + F8/F9)
        │
        ▼
CaptureScheduler (дедлайны: burst 0/100/200 мс + timer 5000 мс, merge 20 мс, max_lateness 100 мс)
        │  due requests
        ▼
DesktopCapture (DXGI Desktop Duplication, центральная ROI в BGRA, BufferPool)
        │  core::Frame + requests
        ▼
DatasetWriter (ограниченная очередь capacity=16, фоновый поток)
   ├── images/frame_00000001.png      (атомарная запись .tmp -> rename)
   ├── session.json                   (метаданные, параметры, QPC-частота)
   ├── frames.jsonl                   (манифест сохранённых кадров + source_qpc)
   ├── events.jsonl                   (жизненный цикл, пропуски, collection_performance)
   └── collector_trace.jsonl          (опционально при --trace-frames: QPC-спаны стадий)
```

Ключевые принципы:
1. **Детерминированный планировщик без I/O:** [`CaptureScheduler`](collection/capture_scheduler.hpp#L34) оперирует только монотонными миллисекундами: не знает про Win32 и диск, объединяет близкие запросы в окне `--merge-ms` (20 мс) и отбрасывает просроченные старше `--max-lateness-ms` (100 мс).
2. **Неблокирующая запись:** [`DatasetWriter`](dataset/dataset_writer.hpp#L23) никогда не заставляет главный цикл ждать кодирования PNG; при заполнении очереди (`--writer-capacity`, по умолчанию 16) запрос фиксируется как пропуск в `events.jsonl`. Ошибки диска сохраняются через `std::exception_ptr` и пробрасываются на `check_error()` / `finish()`.
3. **Устранение аллокаций и page faults:** [`BufferPool`](core/buffer_pool.hpp#L13) переиспользует крупные BGRA-буферы (~1.64 МБ для 640×640) между захватом и фоновым писателем.
4. **Варианты профилирования (`--collect-variant`):**
   - `balanced` (по умолчанию в `--collect`) — освобождение DXGI на паузе, редкий опрос окна, сжатый WIC PNG;
   - `legacy` — исходное поведение захвата без освобождения на паузе;
   - `held` — `balanced` + удержание desktop-кадра до следующего захвата;
   - `png-none` — `held` + PNG без фильтрации строк;
   - `png-store` — `held` + встроенный несжатый PNG ([`encode_png_stored`](dataset/png_encoder.hpp#L11)), минимум CPU, крупнее файлы;
   - `capture-only` / `input-only` — диагностические режимы для замера влияния DXGI/ввода на FPS без записи PNG.

---

## Как работает подсистема инференса и оверлея

```text
CaptureWorker (DXGI thread-affine, при паузе освобождает duplication)
        │  submit(FramePacket)  [один заменяемый слот, без FIFO]
        ▼
inference::Pipeline (фоновый поток)
  1. preprocess::prepare()  -> PreparedInput (RGB float32 NCHW [1,3,H,W] + Transform)
  2. Model::run(input, stop_token) -> std::vector<Candidate> (XYXY в координатах тензора)
  3. postprocess::decode()  -> confidence -> class-aware NMS -> inverse letterbox + clamp -> ROI px
        │  result_version++  + callback -> Win32Event
        ▼
UI-поток (live.cpp): проверка visible(generation, roi, now_ms, ttl_ms) -> WindowsOverlay::show()
```

Ключевые решения:
- **Отсутствие очереди устаревших кадров:** в [`Pipeline`](inference/pipeline.hpp#L36) хранится ровно один слот `pending_`. Новый кадр замещает неначатый старый (`stats.replaced++`), возвращая его буфер в `BufferPool`.
- **Защита от рассинхронизации окна:** `generation_` меняется при смене геометрии/монитора, `revision_` — при паузе/возобновлении. Вызов `invalidate()` поднимает `std::stop_source`, позволяя долгому `Model::run()` прерваться досрочно через [`throw_if_cancelled`](inference/model.hpp#L45). Результат показывается только если `visible()` подтверждает совпадение `generation`, `roi` и возраста кадра (`<= --result-ttl-ms`, по умолчанию 500 мс).
- **Быстрый препроцессинг ([`prepare`](preprocess/preprocessor.cpp#L42)):** если размер ROI совпадает с `ModelSpec::input_size`, выполняется 1:1 путь BGRA→RGB planar с AVX2 без билинейной интерполяции. При разных размерах используется кэш коэффициентов `ResizeMapCache` внутри переиспользуемого [`PreparedInput`](inference/model.hpp#L35).
- **Минимальная работа оверлея:** [`rasterize_into`](render/raster.hpp#L10) отслеживает dirty-прямоугольники предыдущего кадра и очищает только их, не перетирая всю поверхность целиком.

---

## Подключение реальной модели (ONNX Runtime / TensorRT)

Сейчас в [`make_model`](app/inference_model.cpp#L7) подключён только `MockModel`. Чтобы подключить обученную модель YOLO:

1. Реализовать наследника [`inference::Model`](inference/model.hpp#L48):
   - вернуть неизменяемый [`ModelSpec`](inference/model.hpp#L16) (`input_size`, список `classes`, `padding_value = 114`, флаг `output_has_nms`);
   - в `run(const PreparedInput& input, std::stop_token stop)` выполнить инференс на `input.tensor` (формат NCHW RGB `float32`, нормализация `0..1`), декодировать выход в `std::vector<Candidate>` с координатами **XYXY в пикселях входного тензора** (не экрана) и проверять `stop`.
2. Добавить новый `--backend` и путь к весам в [`parse_arguments`](config/app_config.cpp#L25) / [`AppConfig`](config/app_config.hpp#L16).
3. Зарегистрировать создание адаптера в [`make_model`](app/inference_model.cpp#L7) и прилинковать runtime SDK в [`../CMakeLists.txt`](../CMakeLists.txt).
4. Рекомендуется задавать `--input-width 640 --input-height 640` в тон с `--roi-width 640 --roi-height 640`, чтобы работать по 1:1 AVX2 fast-path без ресайза.
