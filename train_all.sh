#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

date '+%d.%m.%Y start %H:%M'

if [ "${1:-}" != '--rl-only' ]; then
    if [ "${1:-}" != '--skip-dataset' ]; then
        echo "===== $(date '+%d.%m.%Y %H:%M') | Разметка ансамблем: общий датасет для MLP и attention ====="
        python -u model_attn/train_val/dataset.py > model_attn/train_val/dataset.log 2>&1

        echo "===== $(date '+%d.%m.%Y %H:%M') | Подготовка тензорного датасета .pt ====="
        python -u model_attn/train_val/prepare.py
    else
        echo '===== Используется готовый тензорный датасет ====='
    fi

    echo "===== $(date '+%d.%m.%Y %H:%M') | MLP: обучение ранкера на CE ====="
    python -u model_mlp/train_val/train.py

    echo "===== $(date '+%d.%m.%Y %H:%M') | Attention: обучение ранкера на CE ====="
    python -u model_attn/train_val/train.py
fi

if [ "${1:-}" != '--rankers-only' ]; then
    echo "===== $(date '+%d.%m.%Y %H:%M') | PCT: обучение на A2C ====="
    python -u model_pct/train_val/train.py

    echo "===== $(date '+%d.%m.%Y %H:%M') | GOPT: обучение на PPO ====="
    python -u model_gopt/train_val/train.py
fi

date '+%d.%m.%Y end %H:%M'
