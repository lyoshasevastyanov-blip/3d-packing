# 3D Packing

Здесь собрано все, начиная от датасета и зависимостей, заканчивая реализациями архитектур моделей и эвристик, кодов обучения и инференса, сервиса для 3D визуализации и движка для проверки гравитации.

---

Кратко про задачу и подход: Укладка коробок на паллету с фиксированным порядком очереди. C++ формирует EMS, кандидатов и признаки; Python выбирает постановки, высоты уровней и картон. В качестве ранкеров кандидатов: эвристики, MLP, AttnModel, PCT (A2C) и GOPT (PPO).

Вход CSV: `length,height,width,mass,description` — размеры в мм, масса в кг. Результат — JSON для 3D-просмотрщика.

```txt
packing_clear/
├── run.py                  # Укладка, выбор скорера и настройки поиска
├── requirements.txt        # CPU/macOS
├── requirements-gpu.txt    # Linux, CUDA 12.1
├── dataset/
│   └── chunk_YYYYMMDD/
│       └── input_sample_*.csv
├── engine/
│   ├── geometry.cpp        # EMS, постановки, опора и метрики
│   ├── heuristics.cpp      # Расчёт MACS
│   ├── features.h          # Признаки моделей
│   ├── packing.h           # Структуры C++
│   ├── settings.h          # Геометрические настройки
│   ├── bridge.cpp          # Интерфейс C++ → Python
│   ├── native.py           # State
│   ├── parallel.py         # CPU-процессы для RL-состояний
│   └── Makefile            # Сборка движка
├── heuristics/             # В каждой: architecture.py и score.py
│   ├── custom/
│   ├── dbl/
│   ├── corner/
│   ├── random/
│   ├── lash/
│   └── macs/
├── model_attn/
│   ├── architecture.py     # Сеть
│   ├── score.py            # Скоры кандидатов
│   ├── weights.pt          # Веса для run.py
│   └── train_val/
│       ├── dataset.py      # Разметка ансамблем MLP (candidates: 1,2,3,5,10,20,50)
│       ├── prepare.py      # JSON → общий тензорный датасет
│       ├── train.py        # Обучение
│       ├── data/           # JSON и train.pt/val.pt
│       └── outputs/        # best.pt, last.pt и логи
├── model_mlp/              # Такая же структура
│   └── train_val/
│       ├── dataset.py      # Разметка ансамблем эвристик; общая логика разметки
│       ├── prepare.py      # Преобразование JSON → .pt
│       └── data.py         # Загрузка и батчи для MLP и attention
├── model_pct/              # Такая же структура; dataset.py описывает RL-эпизод
├── model_gopt/             # Такая же структура; dataset.py описывает RL-эпизод
├── cardboard/
│   └── place.py            # Правила постановки картона
├── physics/
│   ├── check.py            # Проверка JSON, число первых уровней и время симуляции
│   ├── engine.py           # MuJoCo: гравитация и фиксация блоков под картоном
│   ├── render.py           # Последний кадр в PNG
│   └── requirements.txt    # Зависимости физики
└── html/
    ├── index.html          # 3D-просмотрщик
    ├── server.py           # Сервер просмотрщика
    └── three.min.js
```

Установка: Python 3.11, `make` и компилятор C++17. C++ библиотека собирается автоматически на целевой машине. Все команды выполняются из `packing_clear/`.

```bash
python3.11 -m venv .venv311
source .venv311/bin/activate
python -m pip install -r requirements.txt
```

На Linux-сервере с NVIDIA GPU вместо `requirements.txt`:

```bash
python -m pip install -r requirements-gpu.txt
python -c "import torch; print(torch.cuda.is_available())"
```

Сборка паллеты и просмотр результата:

```bash
python run.py --input dataset/chunk_20260807/input_sample_138_20260807_D0040674430.csv --out result.json
python html/server.py
```

Просмотрщик: http://127.0.0.1:8010/. Скореры в `run.py`: `custom`, `dbl`, `corner`, `random`, `lash`, `macs`, `mlp`, `attn`, `pct`, `gopt`.

Проверка гравитации (`--levels 3` — первые три уровня, `0` — все):

```bash
python -m pip install -r physics/requirements.txt
python -m physics.check --input result.json --levels 3
```

Последний кадр с двух углов — `physics/result_left.png` и `physics/result_right.png`, данные — `physics/result.json`. Красным показаны коробки, выходившие за контур. Время проверки блока — `SIMULATION_SECONDS` в `physics/check.py`; после проверки блок фиксируется в исходных координатах вместе с картоном. На Linux без монитора для PNG запускать с `MUJOCO_GL=egl`.

`train_all.sh`: эвристики → разметка и обучение MLP → разметка семью вариантами MLP и обучение attention → PCT → GOPT; при ошибке останавливается. Фоновый запуск из активированного окружения:

```bash
nohup bash train_all.sh > train_all.log 2>&1 &
```

Для обучения на готовых `.pt` без разметки и подготовки добавить `--skip-dataset` после `train_all.sh`.
Для разметки, подготовки `.pt` и обучения только MLP и attention использовать `--rankers-only`.
Для новой разметки и обучения только attention с готовой MLP использовать `--attention-only`.
Для обучения только PCT и GOPT использовать `--rl-only`.

Отдельные запуски:

```bash
python model_mlp/train_val/dataset.py > model_mlp/train_val/dataset.log 2>&1
python model_mlp/train_val/prepare.py
python model_mlp/train_val/train.py
python model_attn/train_val/dataset.py > model_attn/train_val/dataset.log 2>&1
python model_attn/train_val/prepare.py
python model_attn/train_val/train.py
python model_pct/train_val/train.py
python model_gopt/train_val/train.py
```

Настройки — сверху в соответствующих файлах. Обучение настроено на `DEVICE='cuda'`; для CPU поставить `'cpu'`. У MLP/attention `DATA_DEVICE` задаёт хранение всего тензорного датасета (по умолчанию на GPU). MLP — 100 эпох, attention — 50; батч у обеих — 64. `WORKERS` — число CPU-процессов, `ENVIRONMENTS` — число RL-состояний. PCT/GOPT используют исходные CSV без предварительной разметки. После обучения перенести `train_val/outputs/best.pt` в `weights.pt` соответствующей модели.

Учитель attention загружает `model_mlp/train_val/outputs/best.pt` напрямую. Победитель ансамбля: число коробок, плотность с округлением до двух знаков, меньшая высота. Разбиение train/val у ранкеров одинаковое.

Массовое сравнение — в соседней папке `packing_compare/`, запуск `bash run_batch.sh PODOLSK` или `bash run_batch.sh SEVERNI` из активированного окружения. Общий манифест: `batch_runs/holdout300_seed7/manifest.json` (seed=7, 300 паллет, 57 конфигураций). На сервере используются 96 CPU-процессов и `train_val/outputs/best.pt` каждой модели; результаты — в `batch_runs/`, строки метрик и результат физики — в `packing_clear/comparing.log`. Повторный запуск пропускает готовые задачи.
