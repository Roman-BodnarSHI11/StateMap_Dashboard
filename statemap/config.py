"""Шляхи та параметри модуля."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Результати репозиторію PSMADI-dataset-preprocessing (каталог processed/).
DATA = Path(os.environ.get("STATEMAP_DATA", ROOT.parent / "PSMADI-dataset-preprocessing" / "processed"))
ARTIFACTS = Path(os.environ.get("STATEMAP_ARTIFACTS", ROOT / "artifacts"))

# Поділи даних: основний (train – лише нормальна робота) і другий (у train перенесено 30 % test з атаками).
SPLITS = {
    "main": {"title": "Основний поділ", "train": "train.parquet", "val": "val.parquet", "test": "test.parquet"},
    "attacks": {"title": "Друга вибірка (атаки в навчальній)", "train": "attacks/train.parquet",
                "val": "val.parquet", "test": "attacks/test.parquet"},
}

# Ковзні вікна: w = 30 с коротше за найкоротшу атаку (39 с), тож вікно може цілком лежати в атаці,
# і не довше за проміжок 300 с між частинами другої вибірки.
W = 30
STRIDE_TRAIN = 10     # крок вікон для навчання
STRIDE_EVAL = 5       # крок вікон для валідації, тестування й панелі моніторингу
N_REF = 20_000        # опорні вікна навчальної вибірки: карта режимів, kNN-оцінка, UMAP, LOF
K = 10                # кількість сусідів в оцінці s(x), формула (2.2)
Q = 0.99              # квантиль оцінок на валідаційній вибірці для порога τ (1 % хибних тривог)
DIMS = (2, 3)         # розмірності простору проєкції
SEED = 42
# Пристрій для навчання нейромереж: auto (CUDA, якщо доступна, інакше CPU) | cuda | cpu | mps.
# Задається змінною середовища STATEMAP_DEVICE; див. statemap/device.py.
DEVICE = os.environ.get("STATEMAP_DEVICE", "auto")
