from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
from importlib.metadata import version
import json
from pathlib import Path
import sys

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

import family_common as shared


def build_training_index(context: dict, manifest: dict, reference: dict) -> tuple[np.ndarray, int]:
    features = context["feature_columns"]
    p1_original = []
    train_float = []
    p1_rows = 0
    print("[2/4] Index P1 training groups", flush=True)
    for chunk, _ in shared.p1_chunks(context):
        p1_original.append(shared.original_hashes(chunk, features))
        train_float.append(shared.float_hashes(chunk[features].to_numpy(dtype=np.float32)))
        p1_rows += len(chunk)
    if p1_rows != reference["training_rows"]["p1_train_rows"]:
        raise ValueError("P1 training row count does not match model metadata")
    p1_original_groups = np.unique(np.concatenate(p1_original))
    del p1_original
    observed = Counter()
    print("[3/4] Reconstruct old A training groups", flush=True)
    for source, pos, chunk, hashes in shared.source_chunks(features, manifest):
        if source != "A":
            continue
        mask = (shared.buckets(hashes) == 1) & ~np.isin(hashes, p1_original_groups)
        if mask.any():
            selected = chunk.loc[mask]
            observed.update(zip(selected["SourceFile"], selected["OriginalLabel"]))
            train_float.append(shared.float_hashes(selected[features].to_numpy(dtype=np.float32)))
        if pos % 1_000_000 == 0:
            print(f"  A: {pos:,} rows scanned", flush=True)
    expected = {(source, label): count
                for source, labels in reference["ids2018_a_split"]["train_counts_by_file_and_label"].items()
                for label, count in labels.items() if count}
    if dict(observed) != expected or sum(observed.values()) != reference["training_rows"]["ids2018_a_adaptation_rows"]:
        raise ValueError("Reconstructed A training counts do not match model metadata")
    return np.unique(np.concatenate(train_float)), p1_rows + sum(observed.values())


def summarize(confusion: np.ndarray, families: Counter) -> dict:
    return {
        "metrics": shared.metrics_from_confusion(*(int(x) for x in confusion)),
        "per_attack_recall": {
            label: {"support": support, "correct": families[(label, "correct")],
                    "recall": families[(label, "correct")] / support}
            for (label, kind), support in sorted(families.items()) if kind == "support"
        },
    }


def evaluate(context: dict, manifest: dict, model, train_groups: np.ndarray) -> dict:
    features = context["feature_columns"]
    confusion = {name: np.zeros(4, dtype=np.int64) for name in ("A", "B")}
    families = {name: Counter() for name in ("A", "B")}
    excluded = Counter()
    observed = Counter()
    print("[4/4] Evaluate non-training groups from A and B", flush=True)
    with threadpool_limits(limits=1):
        for source, pos, chunk, _ in shared.source_chunks(features, manifest):
            values = chunk[features].to_numpy(dtype=np.float32)
            overlap = np.isin(shared.float_hashes(values), train_groups)
            excluded[source] += int(overlap.sum())
            selected = chunk.iloc[np.flatnonzero(~overlap)]
            values = values[~overlap]
            observed[source] += len(selected)
            if len(selected):
                actual = selected["BinaryLabel"].eq("Attack").to_numpy(dtype=np.uint8)
                probabilities = np.asarray(model.predict_proba(values))[:, 1]
                if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
                    raise ValueError("Invalid prediction probabilities")
                predicted = probabilities >= 0.5
                confusion[source] += np.bincount(actual * 2 + predicted, minlength=4)
                for label, indices in selected.groupby("OriginalLabel", sort=False).indices.items():
                    if label != "Benign":
                        families[source][(label, "support")] += len(indices)
                        families[source][(label, "correct")] += int(predicted[indices].sum())
            if pos % 1_000_000 == 0:
                print(f"  {source}: {pos:,} rows scanned; {observed[source]:,} scored", flush=True)
    return {
        "excluded_train_overlap_rows": dict(excluded),
        "A": summarize(confusion["A"], families["A"]),
        "B": summarize(confusion["B"], families["B"]),
        "combined": summarize(confusion["A"] + confusion["B"], families["A"] + families["B"]),
    }


def main(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    context = shared.validation_models._load_context(shared.VALIDATION_DIR, "P1", current_p1_run=True)
    manifest = json.loads((shared.AB_DIR / "manifest.json").read_text(encoding="utf-8"))
    reference = json.loads((shared.FAMILY_DIR / "candidate_training.json").read_text(encoding="utf-8"))
    b_metadata = json.loads((shared.FAMILY_DIR / "ids2018_b_metrics.json").read_text(encoding="utf-8"))
    if (context["feature_columns"] != manifest["feature_columns"]
            or reference["feature_columns"] != manifest["feature_columns"]
            or reference["ids2018_a_split"]["splitmix64_seed"] != 28
            or reference["ids2018_a_split"]["adaptation_bucket"] != 1
            or reference["ids2018_a_split"]["bucket_count"] != 10
            or reference["threshold"] != 0.5
            or reference["sklearn_version"] != version("scikit-learn")):
        raise ValueError("Model protocol or environment mismatch")
    paths = {
        "model": shared.FAMILY_DIR / "candidate_pipeline.joblib",
        "P1_train": shared.SPLIT_DIR / "train.csv.gz",
        "A": shared.AB_DIR / "A.csv.gz", "B": shared.AB_DIR / "B.csv.gz",
        "A_hashes": shared.AB_DIR / "A_feature_hashes.bin",
        "manifest": shared.AB_DIR / "manifest.json",
        "reference_metadata": shared.FAMILY_DIR / "candidate_training.json",
        "shared_script": Path(shared.__file__), "script": Path(__file__),
    }
    print("[1/4] Verify inputs and model", flush=True)
    hashes = shared.hash_files(paths)
    for name, expected in (("model", reference["model_sha256"]),
                           ("P1_train", reference["p1_train_sha256"]),
                           ("A", reference["ids2018_a_sha256"]),
                           ("A_hashes", reference["ids2018_a_hashes_sha256"]),
                           ("B", b_metadata["B_sha256"])):
        if hashes[name] != expected:
            raise ValueError(f"{name} checksum mismatch")
    model = joblib.load(paths["model"])
    if model.n_features_in_ != len(context["feature_columns"]) or not np.array_equal(model.classes_, [0, 1]):
        raise ValueError("Model feature count or class ordering mismatch")
    shared.write_json(output / "protocol.json", {
        "created": datetime.now().isoformat(), "input_sha256": hashes,
        "packages": {name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "joblib", "threadpoolctl")},
        "model_threshold": 0.5, "feature_columns": context["feature_columns"],
        "selection": "A and previously filtered B, excluding model training groups using float32 feature hash",
        "limits": ["64-bit hashes", "same capture days as training in A", "A and B previously inspected",
                   "B source had A-overlapping rows previously removed", "not a blind independent test"],
    })
    train_groups, train_rows = build_training_index(context, manifest, reference)
    results = evaluate(context, manifest, model, train_groups)
    if hashes != shared.hash_files(paths):
        raise ValueError("An input or script changed during evaluation")
    results["training_rows_reconstructed"] = train_rows
    results["training_float32_groups"] = len(train_groups)
    results["inputs_unchanged"] = True
    shared.write_json(output / "results.json", results)
    for name in ("A", "B", "combined"):
        print(f"{name}: {results[name]['metrics']['rows']:,} rows; macro-F1={results[name]['metrics']['macro_f1']:.6f}", flush=True)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace", line_buffering=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output.resolve())
