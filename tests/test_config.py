import pytest

from src.config import (
    BASE_DIR,
    DATASET_SIZE,
    DEVICE,
    INFERENCE_BATCH_SIZE,
    INFERENCE_CPU_THREADS,
    NORMAL_SAMPLES,
    NUM_LABELS,
    SUSPICIOUS_SAMPLES,
    TEST_RATIO,
    TRAIN_RATIO,
    VALIDATION_RATIO,
)


def test_project_root():
    assert BASE_DIR.exists()
    assert (BASE_DIR / "src").is_dir()


def test_dataset_size():
    assert DATASET_SIZE == 10_000


def test_dataset_balance():
    assert NORMAL_SAMPLES == SUSPICIOUS_SAMPLES
    assert NORMAL_SAMPLES + SUSPICIOUS_SAMPLES == DATASET_SIZE


def test_split_ratios():
    assert TRAIN_RATIO + VALIDATION_RATIO + TEST_RATIO == pytest.approx(1.0)


def test_cpu_only_configuration():
    assert DEVICE == "cpu"


def test_number_of_labels():
    assert NUM_LABELS == 2


def test_inference_configuration():
    assert INFERENCE_BATCH_SIZE > 0
    assert INFERENCE_CPU_THREADS > 0
