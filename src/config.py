from pathlib import Path

# Пути в проекте
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"


# Файлы датасета
DATASET_PATH = RAW_DATA_DIR / "dataset.csv"

TRAIN_DATA_PATH = PROCESSED_DATA_DIR / "train.csv"
VALIDATION_DATA_PATH = PROCESSED_DATA_DIR / "validation.csv"
TEST_DATA_PATH = PROCESSED_DATA_DIR / "test.csv"


# Пути к модулям
BASELINE_MODEL_PATH = MODELS_DIR / "baseline.joblib"
RUBERT_MODEL_DIR = MODELS_DIR / "rubert"

METRICS_PATH = REPORTS_DIR / "metrics.json"


# Воспроизводимость
RANDOM_SEED = 42


# Конфигурация датасета
DATASET_SIZE = 10_000
NORMAL_SAMPLES = 5_000
SUSPICIOUS_SAMPLES = 5_000

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15


# Конфигурация модели
RUBERT_MODEL_NAME = "DeepPavlov/rubert-base-cased"
NUM_LABELS = 2
MAX_SEQUENCE_LENGTH = 128

DEVICE = "cpu"


# Конфигурация интерфейса CPU 
INFERENCE_BATCH_SIZE = 4
INFERENCE_CPU_THREADS = 4


# Целевые показатели оценки
TARGET_ACCURACY = 0.85
TARGET_PRECISION = 0.80
TARGET_RECALL = 0.80
TARGET_F1 = 0.80
