from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
P1_SUPPORT = ROOT / "Research_Process" / "CICIDS2017_P1_P2" / "support"
sys.path.insert(0, str(P1_SUPPORT))
import validation_models

PROCESSED = ROOT / "Dataset" / "Processed"
SPLIT_DIR = PROCESSED / "P1_Random_Group_Aware" / "20261114_024012_45f47887"
VALIDATION_DIR = SPLIT_DIR / "validation_runs" / "20261114_030352_2ac39af2"
AB_DIR = PROCESSED / "IDS2018_AB" / "20261126_073117_30a4ea3d"
CHUNK_ROWS = 20_000
HASH_KEY = f"{42:016x}"
THRESHOLD = 0.5


def float_hashes(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite float32 model input")
    values = values.copy()
    values[values == 0] = 0
    return pd.util.hash_pandas_object(
        pd.DataFrame(values), index=False, hash_key=HASH_KEY
    ).to_numpy(dtype=np.uint64)


def original_hashes(frame: pd.DataFrame, features: list[str]) -> np.ndarray:
    return pd.util.hash_pandas_object(
        frame.loc[:, features], index=False, hash_key=HASH_KEY
    ).to_numpy(dtype=np.uint64)


def hash_files(paths: dict[str, Path]) -> dict[str, str]:
    result = {}
    for name, path in paths.items():
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        result[name] = digest.hexdigest()
    return result


def write_json(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def source_chunks(features: list[str], manifest: dict):
    a_hashes = np.memmap(AB_DIR / "A_feature_hashes.bin", dtype=np.uint64, mode="r")
    if len(a_hashes) != manifest["rows_A"]:
        raise ValueError("A hash artifact has wrong length")
    for source in ("A", "B"):
        position = 0
        path = AB_DIR / f"{source}.csv.gz"
        for chunk in pd.read_csv(path, chunksize=CHUNK_ROWS, float_precision="round_trip"):
            end = position + len(chunk)
            hashes = original_hashes(chunk, features)
            if source == "A" and not np.array_equal(hashes, a_hashes[position:end]):
                raise ValueError("A feature hashes do not match source rows")
            if not chunk["SourceFile"].isin(manifest[f"files_{source}"]).all():
                raise ValueError("Unexpected source file")
            if not chunk["OriginalLabel"].isin(manifest[f"labels_{source}"]).all():
                raise ValueError("Unexpected original label")
            if not chunk["BinaryLabel"].isin(["Normal", "Attack"]).all():
                raise ValueError("Unexpected binary label")
            if not ((chunk["OriginalLabel"] == "Benign") == (chunk["BinaryLabel"] == "Normal")).all():
                raise ValueError("Inconsistent original and binary labels")
            yield source, position, chunk, hashes
            position = end
        if position != manifest[f"rows_{source}"]:
            raise ValueError(f"{source} row count does not match manifest")


def p1_chunks(context: dict):
    for chunk in pd.read_csv(
        SPLIT_DIR / "train.csv.gz", chunksize=CHUNK_ROWS,
        dtype=validation_models._source_dtypes(context), float_precision="round_trip",
    ):
        labels = validation_models._validate_chunk(chunk, context)
        yield chunk, labels


def metrics_from_confusion(tn: int, fp: int, fn: int, tp: int) -> dict:
    rows = tn + fp + fn + tp
    if rows == 0 or tn + fp == 0 or tp + fn == 0:
        raise ValueError("Metrics require non-empty Normal and Attack classes.")
    attack_f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    normal_f1 = 2 * tn / (2 * tn + fp + fn) if 2 * tn + fp + fn else 0.0
    return {
        "rows": rows,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "accuracy": (tn + tp) / rows,
        "attack_precision": tp / (tp + fp) if tp + fp else 0.0,
        "attack_recall": tp / (tp + fn),
        "attack_f1": attack_f1,
        "normal_f1": normal_f1,
        "macro_f1": (normal_f1 + attack_f1) / 2,
        "fpr": fp / (tn + fp),
        "fnr": fn / (tp + fn),
    }
