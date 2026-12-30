import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "support"))
import evaluate_family_remaining as evaluation
import train_family_weighted as training


class FamilyWeightedTest(unittest.TestCase):
    def test_evaluation_main_writes_results_for_frozen_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            p1_dir, a_dir, family_dir = (root / name for name in ("p1", "ab", "family"))
            for path in (p1_dir, a_dir, family_dir):
                path.mkdir()
            p1_path = p1_dir / "train.csv.gz"
            a_path, b_path = a_dir / "A.csv.gz", a_dir / "B.csv.gz"
            hash_path = a_dir / "A_feature_hashes.bin"
            for path in (p1_path, a_path, b_path, hash_path):
                path.write_bytes(b"fixture")
            model_path = family_dir / "candidate_pipeline.joblib"
            model = LogisticRegression().fit([[0.0], [1.0]], [0, 1])
            joblib.dump(model, model_path)
            hashes = evaluation.shared.hash_files({
                "model": model_path, "p1": p1_path, "A": a_path,
                "B": b_path, "A_hashes": hash_path,
            })
            reference = {
                "feature_columns": ["f"],
                "ids2018_a_split": {
                    "splitmix64_seed": 28, "adaptation_bucket": 1, "bucket_count": 10,
                },
                "threshold": 0.5, "sklearn_version": training.sklearn_version,
                "model_sha256": hashes["model"], "p1_train_sha256": hashes["p1"],
                "ids2018_a_sha256": hashes["A"], "ids2018_a_hashes_sha256": hashes["A_hashes"],
            }
            (family_dir / "candidate_training.json").write_text(json.dumps(reference), encoding="utf-8")
            (family_dir / "ids2018_b_metrics.json").write_text(
                json.dumps({"B_sha256": hashes["B"]}), encoding="utf-8"
            )
            (a_dir / "manifest.json").write_text(
                json.dumps({"feature_columns": ["f"]}), encoding="utf-8"
            )
            frame = pd.DataFrame({
                "f": [0.0, 1.0], "BinaryLabel": ["Normal", "Attack"],
                "OriginalLabel": ["Benign", "Bot"],
            })
            chunks = [("A", 0, frame, None), ("B", 0, frame, None)]
            output = root / "evaluation"
            with patch.object(evaluation.shared, "FAMILY_DIR", family_dir), patch.object(
                evaluation.shared, "SPLIT_DIR", p1_dir
            ), patch.object(evaluation.shared, "AB_DIR", a_dir), patch.object(
                evaluation.shared.validation_models, "_load_context",
                return_value={"feature_columns": ["f"]}
            ), patch.object(
                evaluation, "build_training_index", return_value=(np.array([], dtype=np.uint64), 1)
            ), patch.object(evaluation.shared, "source_chunks", return_value=iter(chunks)):
                evaluation.main(output)
            result = json.loads((output / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(result["combined"]["metrics"]["rows"], 4)
            self.assertTrue(result["inputs_unchanged"])
            protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
            self.assertEqual(protocol["input_sha256"]["model"], hashes["model"])

    def test_training_main_writes_new_model_without_overwriting(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            p1_dir, a_dir, family_dir = (root / name for name in ("p1", "ab", "family"))
            for path in (p1_dir, a_dir, family_dir):
                path.mkdir()
            p1 = pd.DataFrame({"f": [1.0, 2.0], "BinaryLabel": ["Normal", "Attack"]})
            values = pd.DataFrame({"f": np.arange(10.0, 200.0)})
            hashes = training.shared.original_hashes(values, ["f"])
            selected = values.loc[training.shared.buckets(hashes) == 1, "f"].iloc[:2].tolist()
            a = pd.DataFrame({
                "f": selected,
                "SourceFile": ["day"] * 2,
                "OriginalLabel": ["Bot", "Benign"],
                "BinaryLabel": ["Attack", "Normal"],
            })
            p1_path = p1_dir / "train.csv.gz"
            a_path = a_dir / "A.csv.gz"
            hash_path = a_dir / "A_feature_hashes.bin"
            p1.to_csv(p1_path, index=False)
            a.to_csv(a_path, index=False)
            training.shared.original_hashes(a, ["f"]).tofile(hash_path)
            split = {
                "run_id": training.shared.SOURCE_RUN_ID,
                "feature_columns": ["f"],
                "split_csv_float_precision": "round_trip",
            }
            (p1_dir / "split_manifest.json").write_text(json.dumps(split), encoding="utf-8")
            manifest = {
                "feature_columns": ["f"], "rows_A": 2,
                "files_A": ["day"], "labels_A": {"Benign": 1, "Bot": 1},
            }
            (a_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            hashes = training.shared.hash_files({
                "p1_train": p1_path, "ids2018_a": a_path, "ids2018_a_hashes": hash_path,
            })
            reference = {
                "candidate_id": "historical",
                "feature_columns": ["f"],
                "ids2018_a_split": {
                    "splitmix64_seed": 28, "bucket_count": 10,
                    "adaptation_bucket": 1, "validation_bucket": 0,
                    "train_counts_by_file_and_label": {"day": {"Bot": 1, "Benign": 1}},
                },
                "family_weight_policy": {
                    "binary_attack_base_weight": 4.0, "normal_base_weight": 1.0,
                    "target_family_multiplier_on_ids2018_a_only": 2.0,
                    "target_families": sorted(training.TARGET_FAMILIES),
                },
                "selected_parameters": {
                    **training.p1_mlp_workflow.FIXED_PARAMETERS,
                    "hidden_layer_sizes": [128], "max_iter": 200,
                },
                "sklearn_version": training.sklearn_version,
                "training_rows": {"combined_rows": 4},
                "p1_train_sha256": hashes["p1_train"],
                "ids2018_a_sha256": hashes["ids2018_a"],
                "ids2018_a_hashes_sha256": hashes["ids2018_a_hashes"],
            }
            (family_dir / "candidate_training.json").write_text(json.dumps(reference), encoding="utf-8")
            context = {
                "run_dir": p1_dir / "validation_runs" / "run",
                "feature_columns": ["f"], "manifest": {"source_train_rows": 2},
            }
            labels_for_p1 = lambda chunk, context: chunk["BinaryLabel"].eq("Attack").to_numpy(dtype=np.uint8)
            pipeline = Pipeline([
                ("scaler", StandardScaler()),
                ("mlp", MLPClassifier(hidden_layer_sizes=(2,), max_iter=2, random_state=42)),
            ])
            output = root / "new_result"
            with patch.object(training.shared, "FAMILY_DIR", family_dir), patch.object(
                training.shared, "AB_DIR", a_dir
            ), patch.object(training.shared, "SPLIT_DIR", p1_dir), patch.object(
                training.validation_models, "_load_context", return_value=context
            ), patch.object(
                training.validation_models, "_source_dtypes",
                return_value={"f": float, "BinaryLabel": str}
            ), patch.object(
                training.validation_models, "_validate_chunk", side_effect=labels_for_p1
            ), patch.object(
                training.p1_mlp_workflow, "_check_resources"
            ), patch.object(training.p1_mlp_workflow, "_pipeline", return_value=pipeline):
                training.main(output)
                self.assertTrue((output / "candidate_pipeline.joblib").is_file())
                report = json.loads((output / "training_report.json").read_text(encoding="utf-8"))
                self.assertEqual(report["training_rows"]["combined_rows"], 4)
                with self.assertRaises(FileExistsError):
                    training.main(output)

    def test_training_weights_and_group_filter(self):
        labels = np.array([0, 1, 1], dtype=np.uint8)
        originals = np.array(["Benign", "Bot", "FTP-BruteForce"])
        np.testing.assert_array_equal(
            training._weight_vector(labels, originals), [1.0, 8.0, 4.0]
        )
        with self.assertRaises(ValueError):
            training._weight_vector(labels, np.array(["Bot", "Bot", "Benign"]))

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            p1 = pd.DataFrame({"f": [1.0, 2.0], "BinaryLabel": ["Normal", "Attack"]})
            all_values = pd.DataFrame({"f": np.arange(10.0, 200.0)})
            all_hashes = training.shared.original_hashes(all_values, ["f"])
            chosen = all_values.loc[
                training.shared.buckets(all_hashes) == training.shared.ADAPTATION_BUCKET,
                "f",
            ].iloc[:2].tolist()
            excluded = all_values.loc[
                training.shared.buckets(all_hashes) != training.shared.ADAPTATION_BUCKET,
                "f",
            ].iloc[0]
            a = pd.DataFrame({
                "f": chosen + [excluded],
                "SourceFile": ["day"] * 3,
                "OriginalLabel": ["Bot", "Benign", "Bot"],
                "BinaryLabel": ["Attack", "Normal", "Attack"],
            })
            p1_path = root / "train.csv.gz"
            a_path = root / "A.csv.gz"
            p1.to_csv(p1_path, index=False)
            a.to_csv(a_path, index=False)
            context = {
                "run_dir": root / "split" / "validation_runs" / "run",
                "manifest": {"source_train_rows": 2},
                "a_files": ["day"],
                "a_labels": ["Benign", "Bot"],
            }
            labels_for_p1 = lambda chunk, context: chunk["BinaryLabel"].eq("Attack").to_numpy(dtype=np.uint8)
            with patch.object(training.validation_models, "_source_dtypes", return_value={"f": float, "BinaryLabel": str}), patch.object(
                training.validation_models, "_validate_chunk", side_effect=labels_for_p1
            ):
                x, y, weights, report = training._write_weighted_arrays(
                    context, p1_path, a_path,
                    training.shared.original_hashes(a, ["f"]),
                    training.shared.original_hashes(p1, ["f"]),
                    ["f"], 4, {"day": {"Bot": 1, "Benign": 1}}, root,
                )
                np.testing.assert_array_equal(y, [0, 1, 1, 0])
                np.testing.assert_allclose(weights, np.array([1, 4, 8, 1]) / 3.5)
                self.assertEqual(report["ids2018_a_adaptation_rows"], 2)
                for array in (x, y, weights):
                    array._mmap.close()

    def test_evaluation_excludes_train_groups_and_pools_confusions(self):
        a = pd.DataFrame({
            "f": [1.0, 2.0, 3.0], "BinaryLabel": ["Normal", "Attack", "Attack"],
            "OriginalLabel": ["Benign", "Bot", "Bot"],
        })
        b = pd.DataFrame({
            "f": [2.0, 4.0, 5.0], "BinaryLabel": ["Attack", "Normal", "Attack"],
            "OriginalLabel": ["Bot", "Benign", "Bot"],
        })
        training_groups = evaluation.shared.float_hashes(np.array([[2.0]], dtype=np.float32))

        class Predictor:
            def predict_proba(self, values):
                attack = (values[:, 0] == 3).astype(float)
                return np.column_stack((1 - attack, attack))

        chunks = [("A", 0, a, None), ("B", 0, b, None)]
        with patch.object(evaluation.shared, "source_chunks", return_value=iter(chunks)):
            result = evaluation.evaluate({"feature_columns": ["f"]}, {}, Predictor(), training_groups)
        self.assertEqual(result["excluded_train_overlap_rows"], {"A": 1, "B": 1})
        metrics = result["combined"]["metrics"]
        self.assertEqual([metrics[k] for k in ("TN", "FP", "FN", "TP")], [2, 0, 1, 1])
        self.assertEqual(result["combined"]["per_attack_recall"]["Bot"]["recall"], 0.5)

    def test_training_index_selects_adaptation_and_excludes_p1_groups(self):
        frame = pd.DataFrame({
            "f": np.arange(10.0, 100.0),
            "SourceFile": ["day"] * 90,
            "OriginalLabel": ["Bot"] * 90,
        })
        hashes = evaluation.shared.original_hashes(frame, ["f"])
        adapted = frame.loc[evaluation.shared.buckets(hashes) == 1].copy()
        other = frame.loc[evaluation.shared.buckets(hashes) != 1].iloc[:1]
        p1 = pd.DataFrame({"f": [adapted.iloc[0]["f"]]})
        frame = pd.concat([adapted.iloc[:2], other], ignore_index=True)
        hashes = evaluation.shared.original_hashes(frame, ["f"])
        reference = {
            "training_rows": {"p1_train_rows": 1, "ids2018_a_adaptation_rows": 1},
            "ids2018_a_split": {"train_counts_by_file_and_label": {"day": {"Bot": 1}}},
        }
        with patch.object(evaluation.shared, "p1_chunks", return_value=iter([(p1, None)])), patch.object(
            evaluation.shared, "source_chunks", return_value=iter([("A", 0, frame, hashes)])
        ):
            groups, count = evaluation.build_training_index(
                {"feature_columns": ["f"]}, {}, reference
            )
        self.assertEqual(count, 2)
        expected = evaluation.shared.float_hashes(
            np.array([[p1.loc[0, "f"]], [frame.loc[1, "f"]]], dtype=np.float32)
        )
        np.testing.assert_array_equal(groups, np.unique(expected))


if __name__ == "__main__":
    unittest.main()
