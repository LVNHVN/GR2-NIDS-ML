from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import screening_helpers as shared


P1_TRAIN = shared.SPLIT_DIR / "train.csv.gz"
P2_DIR = shared.PROCESSED / "P2_Day_Disjoint" / "20261115_031802_3c13ca17"
P2_TRAIN = P2_DIR / "p2_train.csv.gz"
P2_VALIDATION_DIR = P2_DIR / "validation_runs" / "20261115_102529_6dbf209b"
P2_MODEL_NAMES = {
    "p2_decision_tree": "p2_decision_tree_selected_model.joblib",
    "p2_logistic": "p2_logistic_selected_pipeline.joblib",
    "p2_mlp": "p2_mlp_selected_pipeline.joblib",
    "p2_random_forest": "p2_random_forest_selected_model.joblib",
    "p2_xgboost": "p2_xgboost_selected_model.joblib",
}
P1_MODEL_NAMES = {
    "p1_decision_tree": "decision_tree_selected_model.joblib",
    "p1_logistic": "logistic_selected_pipeline.joblib",
    "p1_mlp": "mlp_selected_pipeline.joblib",
    "p1_random_forest": "random_forest_selected_model.joblib",
    "p1_xgboost": "xgboost_selected_model.joblib",
}
CHUNK_ROWS = 20_000
METADATA_COLUMNS = ["SourceFile", "CaptureDay", "OriginalLabel", "BinaryLabel"]


def load_models() -> dict:
    models = {}
    for name, filename in P1_MODEL_NAMES.items():
        models[name] = joblib.load(shared.VALIDATION_DIR / filename)
    for name, filename in P2_MODEL_NAMES.items():
        models[name] = joblib.load(P2_VALIDATION_DIR / filename)
    return models


def p2_train_chunks(features: list[str]):
    columns = features + METADATA_COLUMNS
    for chunk in pd.read_csv(
        P2_TRAIN,
        usecols=columns,
        chunksize=CHUNK_ROWS,
        dtype={**{name: np.float64 for name in features},
               **{name: str for name in METADATA_COLUMNS}},
        float_precision="round_trip",
    ):
        yield chunk


def training_group_hashes(context: dict) -> tuple[np.ndarray, dict[str, int]]:
    features = context["feature_columns"]
    parts = {"P1": [], "P2": []}
    counts = Counter()
    print("[2/5] Hash P1/P2 model training feature groups", flush=True)
    for chunk, _ in shared.p1_chunks(context):
        parts["P1"].append(shared.float_hashes(chunk[features].to_numpy(dtype=np.float32)))
        counts["P1"] += len(chunk)
    for chunk in p2_train_chunks(features):
        values = chunk[features].to_numpy(dtype=np.float32)
        parts["P2"].append(shared.float_hashes(values))
        counts["P2"] += len(chunk)
    p1_train_counts = json.loads(
        (shared.SPLIT_DIR / "split_manifest.json").read_text(encoding="utf-8")
    )["split_counts"]["Train"]
    p2_train_counts = json.loads(
        (P2_DIR / "split_manifest.json").read_text(encoding="utf-8")
    )["counts"]["Train"]
    expected = {
        "P1": p1_train_counts["rows"],
        "P2": sum(p2_train_counts.values()),
    }
    if dict(counts) != expected:
        raise ValueError(f"Training row counts disagree with manifests: {dict(counts)} vs {expected}")
    union = np.unique(np.concatenate(parts["P1"] + parts["P2"]))
    return union, dict(counts)


def evaluate(models: dict, context: dict, manifest: dict, seen_groups: np.ndarray) -> dict:
    features = context["feature_columns"]
    confusion = {name: np.zeros(4, dtype=np.int64) for name in models}
    family_counts = {name: Counter() for name in models}
    source_counts = Counter()
    excluded = Counter()
    print("[3/5] Score all ten frozen models on identical pooled IDS2018 rows", flush=True)
    with threadpool_limits(limits=1):
        for source, position, chunk, _ in shared.source_chunks(features, manifest):
            values = chunk[features].to_numpy(dtype=np.float32, copy=False)
            actual_hashes = shared.float_hashes(values)
            keep = ~np.isin(actual_hashes, seen_groups, assume_unique=False)
            excluded[source] += int((~keep).sum())
            selected = chunk.loc[keep]
            values = values[keep]
            if len(selected):
                actual = selected["BinaryLabel"].eq("Attack").to_numpy(dtype=np.uint8)
                source_counts.update(zip(selected["SourceFile"], selected["OriginalLabel"]))
                family_indices = {
                    label: np.flatnonzero(selected["OriginalLabel"].to_numpy() == label)
                    for label in selected["OriginalLabel"].unique()
                    if label != "Benign"
                }
                for name, model in models.items():
                    probabilities = np.asarray(model.predict_proba(values))
                    classes = np.asarray(model.classes_)
                    positive_columns = np.flatnonzero(classes == 1)
                    if len(positive_columns) != 1:
                        raise ValueError(f"{name} has no unique Attack probability column")
                    attack_probability = probabilities[:, positive_columns[0]]
                    if (attack_probability.shape != (len(values),)
                            or not np.isfinite(attack_probability).all()
                            or ((attack_probability < 0) | (attack_probability > 1)).any()):
                        raise ValueError(f"{name} returned invalid probabilities")
                    predicted = attack_probability >= shared.THRESHOLD
                    confusion[name] += np.bincount(actual * 2 + predicted, minlength=4)
                    for label, indices in family_indices.items():
                        family_counts[name][(label, "support")] += len(indices)
                        family_counts[name][(label, "correct")] += int(predicted[indices].sum())
            if position % 1_000_000 == 0:
                print(
                    f"  {source}: {position:,} rows scanned, "
                    f"{source_counts.total() if hasattr(source_counts, 'total') else sum(source_counts.values()):,} scored",
                    flush=True,
                )
    results = {}
    for name in models:
        metrics = shared.metrics_from_confusion(*(int(value) for value in confusion[name]))
        recalls = {}
        for (label, kind), support in family_counts[name].items():
            if kind == "support":
                correct = family_counts[name][(label, "correct")]
                recalls[label] = {"support": support, "correct": correct, "recall": correct / support}
        results[name] = {"metrics": metrics, "per_attack_recall": recalls}
    return {
        "excluded_model_training_overlap_rows": dict(excluded),
        "rows_by_source_and_label": [
            {"source": source, "label": label, "rows": count}
            for (source, label), count in sorted(source_counts.items())
        ],
        "models": results,
    }


def main(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    context = shared.validation_models._load_context(
        shared.VALIDATION_DIR, "P1", current_p1_run=True
    )
    manifest = json.loads((shared.AB_DIR / "manifest.json").read_text(encoding="utf-8"))
    p2_manifest = json.loads((P2_DIR / "split_manifest.json").read_text(encoding="utf-8"))
    if context["feature_columns"] != manifest["feature_columns"] or context["feature_columns"] != p2_manifest["feature_columns"]:
        raise ValueError("P1, P2 and IDS2018 feature schemas differ")
    models = load_models()
    if any(model.n_features_in_ != len(context["feature_columns"]) for model in models.values()):
        raise ValueError("A model has a different feature count")

    input_paths = {
        "p1_train": P1_TRAIN,
        "p2_train": P2_TRAIN,
        "p1_manifest": shared.SPLIT_DIR / "split_manifest.json",
        "p2_manifest": P2_DIR / "split_manifest.json",
        "p1_validation_manifest": shared.VALIDATION_DIR / "validation_manifest.json",
        "p2_validation_manifest": P2_VALIDATION_DIR / "validation_manifest.json",
        "ids2018_manifest": shared.AB_DIR / "manifest.json",
        "ids2018_A": shared.AB_DIR / "A.csv.gz",
        "ids2018_B": shared.AB_DIR / "B.csv.gz",
        "ids2018_A_hashes": shared.AB_DIR / "A_feature_hashes.bin",
    }
    for name, filename in P1_MODEL_NAMES.items():
        input_paths[name] = shared.VALIDATION_DIR / filename
    for name, filename in P2_MODEL_NAMES.items():
        input_paths[name] = P2_VALIDATION_DIR / filename

    print("[1/5] Freeze inputs, model list, and checksums", flush=True)
    input_hashes = shared.hash_files(input_paths)
    seen_groups, train_counts = training_group_hashes(context)
    np.save(output / "excluded_training_groups.npy", seen_groups, allow_pickle=False)
    results = evaluate(models, context, manifest, seen_groups)
    results["model_training_rows"] = train_counts
    results["excluded_training_feature_groups"] = int(len(seen_groups))
    results["common_scored_rows"] = int(sum(row["rows"] for row in results["rows_by_source_and_label"]))
    if input_hashes != shared.hash_files(input_paths):
        raise ValueError("A source data, model, or manifest changed during evaluation")

    protocol = {
        "created": datetime.now().isoformat(),
        "purpose": "Exploratory cross-dataset screening of the ten frozen P1/P2 selected models",
        "python": sys.version,
        "packages": {name: __import__(name if name != "scikit-learn" else "sklearn").__version__
                     for name in ("numpy", "pandas", "scikit-learn", "joblib", "threadpoolctl")},
        "input_sha256": input_hashes,
        "model_list": list(models),
        "feature_columns": context["feature_columns"],
        "common_evaluation": "processed IDS2018 A and B rows pooled; same eligible rows scored by each model",
        "overlap_policy": "exclude every IDS2018 row whose model float32 feature hash occurs in either P1 Train or P2 Train",
        "model_threshold": shared.THRESHOLD,
        "known_limits": [
            "IDS2018 and prior results have been inspected; this is exploratory, not a blind holdout",
            "processed source combines pre-existing A and B shards; B had previously been filtered for overlap with A",
            "P1 and P2 models were trained under different CICIDS2017 protocols",
            "a pooled score can hide per-family and source-partition weaknesses",
        ],
    }
    shared.write_json(output / "protocol.json", protocol)
    shared.write_json(output / "results.json", results)
    print("[4/5] Rank frozen models on the shared diagnostic set", flush=True)
    ranked = sorted(
        results["models"],
        key=lambda name: (
            -results["models"][name]["metrics"]["macro_f1"],
            -results["models"][name]["metrics"]["attack_recall"],
            results["models"][name]["metrics"]["fpr"],
            name,
        ),
    )
    shared.write_json(output / "ranking.json", {
        "ranking_rule": "Macro-F1 descending; Attack recall descending; FPR ascending; name ascending",
        "ranked_models": [
            {"rank": index + 1, "model": name, **results["models"][name]["metrics"]}
            for index, name in enumerate(ranked)
        ],
    })
    if input_hashes != shared.hash_files(input_paths):
        raise ValueError("A source data, model, or manifest changed before completion")
    print("[5/5] Complete; inputs and ten frozen model artifacts unchanged", flush=True)
    for name in ranked:
        metrics = results["models"][name]["metrics"]
        print(
            f"{name}: Macro-F1={metrics['macro_f1']:.6f}; "
            f"FPR={metrics['fpr']:.6f}; Attack recall={metrics['attack_recall']:.6f}",
            flush=True,
        )


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace", line_buffering=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output.resolve())
