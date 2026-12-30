from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import tempfile
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
from threadpoolctl import threadpool_limits

import family_common as shared
import p1_mlp_workflow

ATTACK_WEIGHT = 4.0
FAMILY_MULTIPLIER = 2.0
TARGET_FAMILIES = {
    "DDOS attack-HOIC", "DDOS attack-LOIC-UDP", "Bot", "DoS attacks-Hulk",
    "Infilteration", "SSH-Bruteforce",
}
CHUNK_ROWS = 20_000
HIDDEN_UNITS = 128
MAX_ITER = 200
LABELS = ("Normal", "Attack")
HASH_KEY = f"{42:016x}"
validation_models = shared.validation_models

def _weight_vector(
    binary_labels: np.ndarray,
    original_labels: np.ndarray | None = None,
) -> np.ndarray:
    labels = np.asarray(binary_labels)
    if (
        labels.ndim != 1
        or not len(labels)
        or not np.isin(labels, [0, 1]).all()
    ):
        raise ValueError("Invalid binary training labels.")
    weights = np.where(labels == 1, ATTACK_WEIGHT, 1.0).astype(np.float32)
    if original_labels is not None:
        original = np.asarray(original_labels, dtype=str)
        if original.shape != labels.shape:
            raise ValueError("Original and binary labels have different shapes.")
        if not ((original == "Benign") == (labels == 0)).all():
            raise ValueError("Original labels do not map to the binary labels.")
        family_mask = np.isin(original, list(TARGET_FAMILIES)) & (labels == 1)
        weights[family_mask] *= FAMILY_MULTIPLIER
    return weights


def _load_p1_hashes(context: dict, split_dir: Path) -> np.ndarray:
    path = split_dir / "train.csv.gz"
    split = json.loads((split_dir / "split_manifest.json").read_text(encoding="utf-8"))
    if (
        split.get("run_id") != shared.SOURCE_RUN_ID
        or split.get("feature_columns") != context["feature_columns"]
        or split.get("split_csv_float_precision") != "round_trip"
    ):
        raise ValueError("P1 Train manifest does not match the candidate schema.")
    parts = []
    rows = 0
    expected_rows = int(context["manifest"]["source_train_rows"])
    for chunk in pd.read_csv(
        path,
        chunksize=CHUNK_ROWS,
        dtype=validation_models._source_dtypes(context),
        float_precision="round_trip",
    ):
        validation_models._validate_chunk(chunk, context)
        hashes = pd.util.hash_pandas_object(
            chunk.loc[:, context["feature_columns"]],
            index=False,
            hash_key=HASH_KEY,
        ).to_numpy(dtype=np.uint64, copy=True)
        parts.append(hashes)
        rows += len(chunk)
        if rows % 200_000 < len(chunk) or rows == expected_rows:
            print(f"  P1 feature-group hashes: {rows:,}/{expected_rows:,}", flush=True)
    if rows != expected_rows:
        raise ValueError("P1 Train row count does not match its manifest.")
    return np.unique(np.concatenate(parts))


def _flatten_counts(counts: dict) -> dict[tuple[str, str], int]:
    return {
        (source, label): int(count)
        for source, labels in counts.items()
        for label, count in labels.items()
    }


def _write_weighted_arrays(
    context: dict,
    p1_train_path: Path,
    a_path: Path,
    a_hashes: np.ndarray,
    p1_hashes: np.ndarray,
    features: list[str],
    rows: int,
    expected_a_training_counts: dict,
    directory: Path,
) -> tuple[np.memmap, np.memmap, np.memmap, dict]:
    x = np.lib.format.open_memmap(
        directory / "x.npy",
        mode="w+",
        dtype=np.float32,
        shape=(rows, len(features)),
    )
    y = np.lib.format.open_memmap(
        directory / "y.npy", mode="w+", dtype=np.uint8, shape=(rows,)
    )
    sample_weight = np.lib.format.open_memmap(
        directory / "weight.npy", mode="w+", dtype=np.float32, shape=(rows,)
    )
    class_counts = Counter()
    a_counts: Counter = Counter()
    family_row_counts: Counter = Counter()
    position = 0
    try:
        split_dir = context["run_dir"].resolve().parent.parent
        expected_p1_rows = int(context["manifest"]["source_train_rows"])
        p1_position = 0
        for chunk in pd.read_csv(
            p1_train_path,
            chunksize=CHUNK_ROWS,
            dtype=validation_models._source_dtypes(context),
            float_precision="round_trip",
        ):
            labels = validation_models._validate_chunk(chunk, context)
            stop = p1_position + len(chunk)
            if stop > expected_p1_rows:
                raise ValueError("P1 Train contains more rows than its manifest.")
            values = chunk[features].to_numpy(dtype=np.float32, copy=False)
            if not np.isfinite(values).all():
                raise ValueError("P1 Train has non-finite features.")
            x[position:position + len(chunk)] = values
            y[position:position + len(chunk)] = labels
            sample_weight[position:position + len(chunk)] = np.where(
                labels == 1, ATTACK_WEIGHT, 1.0
            )
            class_counts.update(
                {
                    name: int(count)
                    for name, count in zip(
                        LABELS, np.bincount(labels, minlength=2)
                    )
                }
            )
            p1_position = stop
            position += len(chunk)
            if p1_position % 200_000 < len(chunk) or p1_position == expected_p1_rows:
                print(
                    f"  P1 training rows: {p1_position:,}/{expected_p1_rows:,}",
                    flush=True,
                )
        if p1_position != expected_p1_rows:
            raise ValueError("P1 Train row count does not match its manifest.")
        p1_train_rows = position

        a_position = 0
        expected_a_rows = len(a_hashes)
        for chunk in pd.read_csv(
            a_path,
            chunksize=CHUNK_ROWS,
            float_precision="round_trip",
        ):
            stop_a = a_position + len(chunk)
            group_hashes = a_hashes[a_position:stop_a]
            shared.verify_hashes(chunk, features, group_hashes)
            overlap = np.isin(group_hashes, p1_hashes, assume_unique=False)
            mask = (shared.buckets(group_hashes) == shared.ADAPTATION_BUCKET) & ~overlap
            if mask.any():
                selected = chunk.loc[mask]
                originals = selected["OriginalLabel"].astype(str).to_numpy()
                binary_text = selected["BinaryLabel"]
                if (
                    not selected["SourceFile"].isin(context["a_files"]).all()
                    or not selected["OriginalLabel"].isin(context["a_labels"]).all()
                    or not binary_text.isin(["Normal", "Attack"]).all()
                ):
                    raise ValueError("Selected IDS2018-A training rows have invalid metadata.")
                labels = binary_text.eq("Attack").to_numpy(dtype=np.uint8)
                if not ((originals == "Benign") == (labels == 0)).all():
                    raise ValueError("IDS2018-A original/binary labels disagree.")
                values = selected[features].to_numpy(dtype=np.float32, copy=False)
                if not np.isfinite(values).all():
                    raise ValueError("IDS2018-A training has non-finite features.")
                stop = position + len(selected)
                if stop > rows:
                    raise ValueError("IDS2018-A training rows exceed the allocation.")
                x[position:stop] = values
                y[position:stop] = labels
                sample_weight[position:stop] = _weight_vector(
                    labels, originals
                )
                a_counts.update(
                    zip(
                        selected["SourceFile"].astype(str),
                        originals,
                    )
                )
                family_row_counts.update(originals)
                class_counts.update(
                    {
                        name: int(count)
                        for name, count in zip(
                            LABELS, np.bincount(labels, minlength=2)
                        )
                    }
                )
                position = stop
            a_position = stop_a
            if a_position % 1_000_000 < len(chunk) or a_position == expected_a_rows:
                print(
                    f"  IDS2018-A rows scanned: {a_position:,}/{expected_a_rows:,}; "
                    f"adaptation rows selected: {position - p1_train_rows:,}",
                    flush=True,
                )
        if a_position != expected_a_rows or position != rows:
            raise ValueError("A training array row counts do not match preflight.")
        if dict(a_counts) != _flatten_counts(expected_a_training_counts):
            raise ValueError("Selected A family counts differ from the frozen split.")

        weights_mean = float(sample_weight.mean(dtype=np.float64))
        if not np.isfinite(weights_mean) or weights_mean <= 0:
            raise ValueError("Training sample weights have an invalid mean.")
        sample_weight[:] = sample_weight[:] / weights_mean
        sample_weight.flush()
        x.flush()
        y.flush()
        observed = np.bincount(y, minlength=2).tolist()
        if observed != [class_counts["Normal"], class_counts["Attack"]]:
            raise ValueError("Combined train class counts failed validation.")
        family_counts = {
            str(name): int(count) for name, count in family_row_counts.items()
        }
        return x, y, sample_weight, {
            "p1_train_rows": p1_train_rows,
            "ids2018_a_adaptation_rows": position - p1_train_rows,
            "combined_rows": position,
            "combined_class_counts": dict(class_counts),
            "ids2018_a_adaptation_counts_by_file_and_label": {
                source: {
                    label: int(count)
                    for (src, label), count in a_counts.items()
                    if src == source
                }
                for source in sorted({source for source, _ in a_counts})
            },
            "ids2018_a_adaptation_family_counts": family_counts,
            "sample_weight_mean_after_normalization": float(
                sample_weight.mean(dtype=np.float64)
            ),
            "sample_weight_min": float(sample_weight.min()),
            "sample_weight_max": float(sample_weight.max()),
        }
    except BaseException:
        for array in (x, y, sample_weight):
            array.flush()
            array._mmap.close()
        raise


def main(output: Path) -> None:
    reference = json.loads(
        (shared.FAMILY_DIR / "candidate_training.json").read_text(encoding="utf-8")
    )
    manifest = json.loads((shared.AB_DIR / "manifest.json").read_text(encoding="utf-8"))
    context = validation_models._load_context(
        shared.VALIDATION_DIR, "P1", current_p1_run=True
    )
    features = context["feature_columns"]
    split = reference["ids2018_a_split"]
    policy = reference["family_weight_policy"]
    expected_parameters = {
        **p1_mlp_workflow.FIXED_PARAMETERS,
        "hidden_layer_sizes": [HIDDEN_UNITS],
        "max_iter": MAX_ITER,
    }
    if (
        features != reference["feature_columns"]
        or features != manifest["feature_columns"]
        or reference["selected_parameters"] != expected_parameters
        or split["splitmix64_seed"] != shared.GROUP_HASH_SEED
        or split["bucket_count"] != shared.BUCKET_COUNT
        or split["adaptation_bucket"] != shared.ADAPTATION_BUCKET
        or split["validation_bucket"] != shared.VALIDATION_BUCKET
        or policy["binary_attack_base_weight"] != ATTACK_WEIGHT
        or policy["normal_base_weight"] != 1.0
        or policy["target_family_multiplier_on_ids2018_a_only"] != FAMILY_MULTIPLIER
        or set(policy["target_families"]) != TARGET_FAMILIES
        or reference["sklearn_version"] != sklearn_version
    ):
        raise ValueError("Historical configuration, schema, or environment does not match.")

    paths = {
        "p1_train": shared.SPLIT_DIR / "train.csv.gz",
        "ids2018_a": shared.AB_DIR / "A.csv.gz",
        "ids2018_a_hashes": shared.AB_DIR / "A_feature_hashes.bin",
    }
    initial_hashes = shared.hash_files(paths)
    if any(
        initial_hashes[name] != reference[reference_name]
        for name, reference_name in (
            ("p1_train", "p1_train_sha256"),
            ("ids2018_a", "ids2018_a_sha256"),
            ("ids2018_a_hashes", "ids2018_a_hashes_sha256"),
        )
    ):
        raise ValueError("Training input checksums do not match historical metadata.")
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")
    output.mkdir(parents=True, exist_ok=False)

    a_hashes = np.memmap(paths["ids2018_a_hashes"], dtype=np.uint64, mode="r")
    if len(a_hashes) != manifest["rows_A"]:
        raise ValueError("IDS2018-A hash count does not match the manifest.")
    p1_hashes = _load_p1_hashes(context, shared.SPLIT_DIR)
    context["a_files"] = manifest["files_A"]
    context["a_labels"] = list(manifest["labels_A"])
    rows = int(reference["training_rows"]["combined_rows"])
    matrix_bytes = rows * len(features) * np.dtype(np.float32).itemsize
    weight_bytes = rows * np.dtype(np.float32).itemsize
    p1_mlp_workflow._check_resources(output, matrix_bytes + weight_bytes)

    with tempfile.TemporaryDirectory(prefix=".family_weighted_fit_", dir=output) as temp:
        x, y, weights, training_rows = _write_weighted_arrays(
            context, paths["p1_train"], paths["ids2018_a"], a_hashes, p1_hashes,
            features, rows, split["train_counts_by_file_and_label"], Path(temp),
        )
        if not np.isclose(training_rows["sample_weight_mean_after_normalization"], 1.0, atol=1e-5):
            raise ValueError("Normalized sample weights do not have unit mean.")
        pipeline = p1_mlp_workflow._pipeline(HIDDEN_UNITS, max_iter=MAX_ITER)
        pipeline.set_params(mlp__verbose=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            started = time.perf_counter()
            with threadpool_limits(limits=1):
                pipeline.fit(x, y, mlp__sample_weight=weights)
            fit_seconds = time.perf_counter() - started
        for item in caught:
            print(f"Training warning: {item.category.__name__}: {item.message}", flush=True)
        pipeline.set_params(mlp__verbose=False)
        for array in (x, y, weights):
            array.flush()
            array._mmap.close()
        del x, y, weights
    gc.collect()

    if initial_hashes != shared.hash_files(paths):
        raise ValueError("A training input changed during fitting.")
    model_path = output / "candidate_pipeline.joblib"
    joblib.dump(pipeline, model_path, compress=3)
    model_hash = shared.hash_files({"model": model_path})["model"]
    estimator = pipeline.named_steps["mlp"]
    report = {
        "source": "re-run based on historical family-weighted configuration",
        "reference_candidate_id": reference["candidate_id"],
        "model_sha256": model_hash,
        "input_sha256": initial_hashes,
        "training_rows": training_rows,
        "selected_parameters": reference["selected_parameters"],
        "family_weight_policy": policy,
        "sklearn_version": sklearn_version,
        "fit_seconds": fit_seconds,
        "n_iter": int(estimator.n_iter_),
        "final_loss": float(estimator.loss_),
        "warnings": [f"{item.category.__name__}: {item.message}" for item in caught],
    }
    shared.write_json(output / "training_report.json", report)
    print(f"Model: {model_path}\nSHA-256: {model_hash}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output.resolve())
