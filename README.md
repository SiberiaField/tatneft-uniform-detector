# Tatneft Uniform Detector

Классификация наличия спецодежды (униформы «Татнефти») на кропах людей с использованием **EfficientNet-B0**.

## Описание проекта

Система решает задачу бинарной классификации изображений людей на два класса:

- `in_uniform` (`1`) — человек в спецодежде;
- `no_uniform` (`0`) — человек без спецодежды.

### Ключевые особенности

- **Модель**: стандартный `EfficientNet-B0` (`torchvision`) с замороженными первыми двумя блоками признаков (`frozen_layers=2`) и `Dropout2d` во время обучения. В финальный `.pt`-артефакт сохраняются чистые веса `EfficientNet-B0`, что позволяет напрямую экспортировать модель в ONNX, TensorRT и RKNN.
- **Устойчивость к дневному и ночному режиму**: при обучении применяется вероятностный перевод в оттенки серого (`ToGray`, `p=0.25`) и сильные аугментации Albumentations (перспектива, оптические искажения, CLAHE, цветовые сдвиги, дождь/блики, размытие, шум, сжатие JPEG, аффинные преобразования, `CoarseDropout`). Валидация выполняется отдельно на цветных и ч/б изображениях, лучший чекпоинт выбирается по среднему лоссу `validation/combined_loss`.
- **Данные**: подготовленный датасет опубликован без авторизации на Hugging Face: [levgik/Tatneft-uniform](https://huggingface.co/datasets/levgik/Tatneft-uniform).
  - `train/in_uniform/`: 5 196 изображений
  - `train/no_uniform/`: 6 937 изображений
  - `val/in_uniform/`: 173 изображения
  - `val/no_uniform/`: 48 изображений
  - `metadata.csv`: таблица меток (`file_path,split,label,class_name,source`)
- **Инфраструктура**: управление зависимостями через `uv`, иерархические конфиги **Hydra**, обучение на **PyTorch Lightning**, трекинг экспериментов в **MLflow**, версионирование данных через **DVC**, единая точка входа **Fire + Hydra Compose API** (`commands.py`), автоматические проверки качества через **pre-commit**.

### Структура репозитория

```text
.
├── configs/                        # Иерархические YAML-конфиги Hydra
│   ├── config.yaml
│   ├── data/default.yaml
│   ├── export/default.yaml
│   ├── infer/default.yaml
│   ├── logging/mlflow.yaml
│   ├── model/efficientnet_b0.yaml
│   └── train/default.yaml
├── plots/                          # Графики обучения и валидации
├── tatneft_uniform_detector/
│   ├── commands.py                 # Единая CLI-точка входа (Fire + Hydra)
│   ├── config_utils.py             # Загрузка конфига через Hydra Compose API
│   ├── data/
│   │   ├── datamodule.py           # UniformCropDataset и UniformDataModule
│   │   ├── download.py             # Загрузка через DVC / Hugging Face Hub
│   │   └── transforms.py           # Аугментации Albumentations
│   ├── export/
│   │   ├── to_onnx.py              # Экспорт .pt -> .onnx с верификацией
│   │   ├── to_rknn.py              # Экспорт .onnx -> .rknn (RK3588, FP16)
│   │   └── to_tensorrt.py          # Экспорт .onnx -> .engine (TensorRT)
│   ├── models/
│   │   └── efficientnet.py         # Билдер и загрузчик EfficientNet-B0
│   ├── serving/
│   │   └── mlflow_model.py         # Упаковка ONNX-модели для MLflow Serving
│   ├── infer.py                    # Лёгкий standalone ONNX-инференс
│   ├── metrics.py                  # Метрики, bootstrap 95% ДИ и графики
│   └── train.py                    # Обучение на PyTorch Lightning + MLflow
├── .dvc/                           # Конфигурация DVC
├── .flake8                         # Настройки flake8
├── .pre-commit-config.yaml         # Хуки pre-commit
├── data.dvc                        # DVC-манифест датасета
├── pyproject.toml                  # Зависимости и настройки инструментов
└── uv.lock                         # Зафиксированные версии зависимостей
```

---

## Setup

### 1. Клонирование и установка окружения

Требуется Python `>=3.10` и [`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/SiberiaField/tatneft-uniform-detector.git
cd tatneft-uniform-detector
uv sync
```

Для экспорта в TensorRT или RKNN (RK3588) установите нужное дополнение:

```bash
uv sync --extra tensorrt   # для сборки TensorRT engine
uv sync --extra rknn       # для конвертации в RKNN (x86_64 Linux)
```

### 2. Настройка `pre-commit`

```bash
uv run pre-commit install
uv run pre-commit run -a
```

Включённые проверки: `pre-commit-hooks`, `black`, `isort`, `flake8`, `prettier`.

### 3. Запуск локального MLflow (для логирования обучения)

По умолчанию конфиг `configs/logging/mlflow.yaml` указывает на `http://127.0.0.1:8080`. Если сервер ещё не запущен, поднимите его командой:

```bash
uv run mlflow server --host 127.0.0.1 --port 8080
```

При необходимости адрес можно переопределить переменной окружения `MLFLOW_TRACKING_URI` или параметром Hydra `logging.tracking_uri=...`.

---

## Train

Все этапы доступны через единую точку входа `tatneft_uniform_detector.commands` (или скрипт `tatneft-uniform`).

### Загрузка данных

При запуске обучения или инференса данные подтягиваются автоматически: сначала выполняется попытка `dvc pull` через DVC Python API (`data.use_dvc=true` по умолчанию, локальный remote настроен в `.dvc/config`), а при отсутствии локального хранилища автоматически срабатывает fallback `download_data()` с загрузкой из Hugging Face Hub без авторизации (`token=False`) по зафиксированной ревизии `data.revision` из `configs/data/default.yaml`.

Отдельный вызов загрузки:

```bash
uv run python -m tatneft_uniform_detector.commands download_data
```

### Запуск обучения

Базовый запуск с гиперпараметрами из `configs/`:

```bash
uv run python -m tatneft_uniform_detector.commands train
```

Пример переопределения параметров через Hydra:

```bash
uv run python -m tatneft_uniform_detector.commands train \
  train.epochs=20 \
  data.batch_size=32 \
  train.learning_rate=5e-5 \
  logging.tracking_uri=http://127.0.0.1:8080
```

Во время обучения:

- логируются гиперпараметры, `git_commit_id`, `train/loss`, `train/lr`, а также `validation/combined_loss` и метрики (`accuracy`, `precision`, `recall`, `f1`, `f1_macro`, `roc_auc`) отдельно для `grayscale` (с 95% bootstrap ДИ) и `color` валидаций;
- лучший чекпоинт сохраняется по минимальному `validation/combined_loss` в `artifacts/efficientnet_b0_uniform.pt`;
- три итоговых графика сохраняются в директорию `plots/` и дублируются в MLflow:
  - `plots/training_curves.png`
  - `plots/validation_grayscale_metrics.png`
  - `plots/validation_color_metrics.png`

---

## Production preparation

### 1. Экспорт в ONNX

Конвертирует обученный `.pt`-чекпоинт в `.onnx`, проверяет граф через `onnx.checker` и сверяет численную эквивалентность выходов PyTorch vs ONNX Runtime:

```bash
uv run python -m tatneft_uniform_detector.commands export_onnx
```

Результат: `artifacts/efficientnet_b0_uniform.onnx`.

### 2. Экспорт в TensorRT

Собирает сериализованный TensorRT engine из ONNX (с FP16 при поддержке GPU и optimization profile для динамического батча):

```bash
uv run python -m tatneft_uniform_detector.commands export_tensorrt
```

Результат: `artifacts/efficientnet_b0_uniform.engine`.

### 3. Экспорт в RKNN (RK3588, FP16)

Конвертирует ONNX в FP16 `.rknn` под платформу `rk3588` со встроенной ImageNet-нормализацией и автоматической пост-валидацией в симуляторе против ONNX Runtime:

```bash
uv run python -m tatneft_uniform_detector.commands export_rknn
```

Результат: `artifacts/efficientnet_b0_uniform_rk3588_fp16.rknn`.

### 4. Упаковка для MLflow Serving

Создаёт самодостаточный MLflow PyFunc-пакет поверх ONNX-модели:

```bash
uv run python -m tatneft_uniform_detector.commands prepare_serving
```

Результат: директория `artifacts/mlflow_model/`.

### Состав поставки

Для запуска инференса достаточно:

- файла модели `artifacts/efficientnet_b0_uniform.onnx` (или `.engine` / `.rknn` для соответствующего рантайма);
- модуля `tatneft_uniform_detector/infer.py` и минимального набора зависимостей (`numpy`, `onnxruntime`, `pillow`, `fire`).

---

## Infer

### Локальный ONNX-инференс

Код предсказания вынесен в отдельный лёгкий модуль `tatneft_uniform_detector/infer.py` и **не требует** `torch`, `lightning`, `albumentations` или `matplotlib`.

Запуск на папке изображений или одном файле:

```bash
# На папке (по умолчанию data/val/in_uniform)
uv run python -m tatneft_uniform_detector.commands infer \
  infer.input_path=data/val/in_uniform \
  infer.output_path=artifacts/predictions.csv

# На одном изображении
uv run python -m tatneft_uniform_detector.commands infer \
  infer.input_path=data/val/in_uniform/fooled_tatneft_200__20231002-NA-NA-u_b7351e8fb8_frame_00242676_id_18316_visibility_0.949_class_0.320.jpg
```

**Формат входных данных**: RGB-изображения (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`), содержащие кроп человека. Пример данных находится в `data/val/in_uniform/`.

**Формат выходных данных** (`artifacts/predictions.csv`):

```csv
image_path,uniform_prob,predicted_label,predicted_class
data/val/in_uniform/fooled_tatneft_200__20231002-NA-NA-u_b7351e8fb8_frame_00242676_id_18316_visibility_0.949_class_0.320.jpg,0.9412,1,in_uniform
```

### MLflow Serving

1. Запустите сервер поверх упакованной модели:

```bash
uv run mlflow models serve \
  -m artifacts/mlflow_model \
  -p 5001 \
  --no-conda
```

2. Отправьте запрос с путём до изображения (`image_path`) или base64-кодированным изображением (`image_base64`):

```bash
curl -X POST http://127.0.0.1:5001/invocations \
  -H "Content-Type: application/json" \
  -d '{"dataframe_records": [{"image_path": "data/val/in_uniform/fooled_tatneft_200__20231002-NA-NA-u_b7351e8fb8_frame_00242676_id_18316_visibility_0.949_class_0.320.jpg"}]}'
```

Ответ содержит `uniform_prob`, `predicted_label` (`0`/`1`) и `predicted_class` (`no_uniform`/`in_uniform`).
