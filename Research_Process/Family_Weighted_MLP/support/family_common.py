from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
SCREENING_SUPPORT = ROOT / "Research_Process" / "IDS2018_10_Model_Screen" / "support"
sys.path.insert(0, str(SCREENING_SUPPORT))
from screening_helpers import (
    AB_DIR,
    CHUNK_ROWS,
    PROCESSED,
    SPLIT_DIR,
    THRESHOLD,
    VALIDATION_DIR,
    float_hashes,
    hash_files,
    metrics_from_confusion,
    original_hashes,
    p1_chunks,
    source_chunks,
    validation_models,
    write_json,
)

SOURCE_RUN_ID = "20261114_024012_45f47887"
FAMILY_DIR = (
    VALIDATION_DIR / "candidates" / "mlp_family_weighted_20261224_101215_6c25946b"
)
GROUP_HASH_SEED = 28
BUCKET_COUNT = 10
ADAPTATION_BUCKET = 1
VALIDATION_BUCKET = 0


def buckets(hashes: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        value = np.asarray(hashes, dtype=np.uint64) ^ np.uint64(GROUP_HASH_SEED)
        value += np.uint64(0x9E3779B97F4A7C15)
        value = (value ^ (value >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        value = (value ^ (value >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        value ^= value >> np.uint64(31)
    return (value % np.uint64(BUCKET_COUNT)).astype(np.uint8)


def verify_hashes(frame, features: list[str], expected: np.ndarray) -> None:
    if not np.array_equal(original_hashes(frame, features), expected):
        raise ValueError("IDS2018-A feature hash file is not aligned with its CSV.")
