import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "support"))
import evaluate_initial_models_on_ids2018 as screening


class ScreeningTest(unittest.TestCase):
    def test_hash_normalizes_signed_zero_and_rejects_nonfinite_values(self):
        hashes = screening.shared.float_hashes(
            np.array([[0.0], [-0.0]], dtype=np.float32)
        )
        self.assertEqual(hashes[0], hashes[1])
        with self.assertRaises(ValueError):
            screening.shared.float_hashes(np.array([[np.inf]], dtype=np.float32))

    def test_models_use_same_rows_and_class_one_probability(self):
        frame = pd.DataFrame({
            "f": [1.0, 2.0, 3.0],
            "BinaryLabel": ["Normal", "Attack", "Attack"],
            "OriginalLabel": ["Benign", "Bot", "Bot"],
            "SourceFile": ["day"] * 3,
        })
        seen = screening.shared.float_hashes(np.array([[2.0]], dtype=np.float32))

        class Predictor:
            classes_ = np.array([1, 0])

            def predict_proba(self, values):
                attack = (values[:, 0] == 3.0).astype(float)
                return np.column_stack((attack, 1 - attack))

        with patch.object(
            screening.shared,
            "source_chunks",
            return_value=iter([("A", 0, frame, np.array([10, 11, 12]))]),
        ):
            result = screening.evaluate(
                {"p1": Predictor(), "p2": Predictor()},
                {"feature_columns": ["f"]},
                {},
                seen,
            )

        self.assertEqual(result["excluded_model_training_overlap_rows"], {"A": 1})
        for model in result["models"].values():
            self.assertEqual(model["metrics"]["rows"], 2)
            self.assertEqual(model["metrics"]["TN"], 1)
            self.assertEqual(model["metrics"]["TP"], 1)
            self.assertEqual(model["per_attack_recall"]["Bot"]["support"], 1)
        self.assertEqual(
            result["models"]["p1"]["metrics"],
            result["models"]["p2"]["metrics"],
        )

    def test_saved_source_chunks_validate_hashes_and_row_counts(self):
        frame = pd.DataFrame({
            "f": [1.0, 2.0],
            "SourceFile": ["day"] * 2,
            "OriginalLabel": ["Benign", "Bot"],
            "BinaryLabel": ["Normal", "Attack"],
        })
        manifest = {
            "rows_A": 2, "rows_B": 2,
            "files_A": ["day"], "files_B": ["day"],
            "labels_A": ["Benign", "Bot"], "labels_B": ["Benign", "Bot"],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            for source in ("A", "B"):
                frame.to_csv(path / f"{source}.csv.gz", index=False)
            screening.shared.original_hashes(frame, ["f"]).tofile(
                path / "A_feature_hashes.bin"
            )
            with patch.object(screening.shared, "AB_DIR", path):
                chunks = list(screening.shared.source_chunks(["f"], manifest))
                self.assertEqual([item[0] for item in chunks], ["A", "B"])
                self.assertEqual([len(item[2]) for item in chunks], [2, 2])
                bad_manifest = {**manifest, "rows_B": 3}
                with self.assertRaisesRegex(ValueError, "row count"):
                    list(screening.shared.source_chunks(["f"], bad_manifest))


if __name__ == "__main__":
    unittest.main()
