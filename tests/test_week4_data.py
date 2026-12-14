"""Check Week 4 data provenance using tiny temporary prepared artifacts."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from retrieval.common import file_fingerprint, load_week4_data, validate_baseline_settings


class Week4DataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.root_patch = patch("retrieval.common.PROJECT_ROOT", self.root)
        self.root_patch.start()
        self.addCleanup(self.root_patch.stop)
        self.data = self.root / "data/processed/debug"
        self.benchmark = self.data / "benchmark"
        self.benchmark.mkdir(parents=True)
        (self.root / "configs").mkdir()
        self.config = {
            "data_dir": "data/processed/debug",
            "benchmark_dir": "data/processed/debug/benchmark",
            "history_start": "2020-01-06",
            "retrieval_train_start": "2020-01-13",
            "retrieval_train_end_exclusive": "2020-01-27",
            "ranker_train_end_exclusive": "2020-02-10",
            "validation_end_exclusive": "2020-02-17",
            "test_end_exclusive": "2020-02-24",
            "target_days": 7,
            "candidate_count": 100,
            "recommendation_count": 10,
            "repeat_purchases_allowed": True,
            "sampling_seed": 42,
        }
        self.baselines = {
            "seed": 42, "popularity_windows": [7, 28],
            "fallback_window_days": 28, "category_window_days": 28,
            "cooccurrence": {"neighbors_per_item": 50},
            "bpr": {
                "embedding_dim": 32, "batch_size": 256, "epochs": 10,
                "learning_rate": 0.001, "l2": 0.0001,
                "seed": 42, "device": "cpu", "num_threads": 2,
            },
            "error_analysis": {"successes": 10, "failures": 10},
        }
        self.preparation = {
            "run": "debug", "sampling_seed": 42,
            "dates": {
                "observation_start": "2020-01-06",
                "observation_end_exclusive": "2020-02-24",
                "A_start": "2020-01-13", "A_end_exclusive": "2020-01-27",
            },
            "counts": {"selected_users": 2, "transaction_rows": 4, "metadata_items": 4},
        }
        self.events = pd.DataFrame([
            ("u1", "001", "2020-01-06"),
            ("u1", "002", "2020-01-13"),
            ("u2", "001", "2020-01-20"),
            ("u1", "003", "2020-02-10"),
        ], columns=["user_id", "item_id", "event_date"])
        self.events["event_date"] = pd.to_datetime(self.events["event_date"])
        self.catalog = pd.DataFrame({
            "item_id": ["000", "001", "002"],
            "first_seen_date": pd.to_datetime(["2019-01-01", "2020-01-06", "2020-01-13"]),
        })
        self.items = pd.DataFrame({
            "item_id": ["000", "001", "002", "003"],
            "category": ["shirts", "shirts", "trousers", "shirts"],
        })
        self.write_json("configs/splits.json", self.config)
        self.write_json("configs/baselines.json", self.baselines)
        self.write_json("data/processed/debug/manifest.json", self.preparation)
        self.events.to_parquet(self.data / "events.parquet", index=False)
        pd.DataFrame({"user_id": ["u1", "u2"]}).to_parquet(
            self.data / "debug_users.parquet", index=False,
        )
        self.catalog.to_parquet(self.benchmark / "catalog.parquet", index=False)
        self.items.to_parquet(self.data / "items.parquet", index=False)
        self.refresh_benchmark_manifest()

    def write_json(self, relative_path, value):
        (self.root / relative_path).write_text(json.dumps(value), encoding="utf-8")

    def refresh_benchmark_manifest(self, config=None):
        self.evaluation = {
            "config": self.config if config is None else config,
            "counts": {"catalog_items": len(self.catalog)},
            "input_fingerprints": {
                "config": file_fingerprint(self.root / "configs/splits.json"),
                "prepared_manifest": file_fingerprint(self.data / "manifest.json"),
                "events": file_fingerprint(self.data / "events.parquet"),
                "cohort": file_fingerprint(self.data / "debug_users.parquet"),
                "catalog": file_fingerprint(self.benchmark / "catalog.parquet"),
            },
        }
        self.write_json("data/processed/debug/benchmark/evaluation_manifest.json", self.evaluation)

    def test_valid_data_preserves_full_catalog_and_creates_no_outputs(self):
        loaded = load_week4_data()
        self.assertEqual(set(loaded["catalog"]["item_id"]), {"000", "001", "002"})
        self.assertNotIn("000", set(loaded["events"]["item_id"]))
        self.assertEqual(loaded["train_end"], pd.Timestamp("2020-01-27"))
        self.assertEqual(loaded["artifact_dir"], self.root / "artifacts/debug")
        self.assertEqual(loaded["report_dir"], self.root / "reports/debug")
        self.assertFalse((self.root / "artifacts").exists())
        self.assertFalse((self.root / "reports").exists())
        self.assertEqual(loaded["provenance"]["sampling_seed"], 42)
        # Loader works without requests/targets, so fitting cannot inspect labels.
        self.assertFalse((self.benchmark / "targets.parquet").exists())

    def test_candidate_budget_and_model_settings_can_change_without_new_fit_provenance(self):
        original = load_week4_data()["provenance"]
        self.config["candidate_count"] = 300
        self.baselines["bpr"]["epochs"] = 20
        self.baselines["popularity_windows"] = [14, 28]
        self.write_json("configs/splits.json", self.config)
        self.write_json("configs/baselines.json", self.baselines)
        loaded = load_week4_data()
        self.assertEqual(loaded["provenance"], original)
        self.assertEqual(loaded["config"]["candidate_count"], 300)
        # Rebuilding the same benchmark with a different retrieval budget
        # changes its manifest, but does not change fitted data provenance.
        self.refresh_benchmark_manifest()
        self.assertEqual(load_week4_data()["provenance"], original)

    def test_changed_seed_is_rejected_against_benchmark_and_prepared_cohort(self):
        changed = dict(self.config, sampling_seed=43)
        self.write_json("configs/splits.json", changed)
        with self.assertRaisesRegex(ValueError, "Benchmark settings changed"):
            load_week4_data()
        self.refresh_benchmark_manifest(config=changed)
        with self.assertRaisesRegex(ValueError, "Sampling seed differs"):
            load_week4_data()

    def test_modified_events_fail_the_frozen_fingerprint_check(self):
        changed = self.events.copy()
        changed.loc[0, "item_id"] = "002"
        changed.to_parquet(self.data / "events.parquet", index=False)
        with self.assertRaisesRegex(ValueError, "events fingerprint"):
            load_week4_data()

    def test_modified_preparation_manifest_fails_fingerprint_check(self):
        self.preparation["note"] = "changed after benchmark creation"
        self.write_json("data/processed/debug/manifest.json", self.preparation)
        with self.assertRaisesRegex(ValueError, "prepared_manifest fingerprint"):
            load_week4_data()

    def test_future_catalog_item_is_rejected_even_with_matching_fingerprint(self):
        self.catalog.loc[0, "first_seen_date"] = pd.Timestamp("2020-01-27")
        self.catalog.to_parquet(self.benchmark / "catalog.parquet", index=False)
        self.refresh_benchmark_manifest()
        with self.assertRaisesRegex(ValueError, "on/after the A cutoff"):
            load_week4_data()

    def test_cohort_cannot_be_selected_using_only_future_activity(self):
        self.events.loc[self.events["user_id"].eq("u2"), "event_date"] = pd.Timestamp("2020-02-10")
        self.events.to_parquet(self.data / "events.parquet", index=False)
        self.refresh_benchmark_manifest()
        with self.assertRaisesRegex(ValueError, "purchases in A"):
            load_week4_data()

    def test_numeric_catalog_ids_are_rejected_instead_of_losing_leading_zeros(self):
        self.catalog["item_id"] = [0, 1, 2]
        self.catalog.to_parquet(self.benchmark / "catalog.parquet", index=False)
        self.refresh_benchmark_manifest()
        with self.assertRaisesRegex(ValueError, "string IDs"):
            load_week4_data()

    def test_events_at_observation_endpoint_are_rejected(self):
        self.events.loc[3, "event_date"] = pd.Timestamp("2020-02-24")
        self.events.to_parquet(self.data / "events.parquet", index=False)
        self.refresh_benchmark_manifest()
        with self.assertRaisesRegex(ValueError, "outside the recorded observation"):
            load_week4_data()

    def test_missing_catalog_metadata_is_rejected(self):
        self.items = self.items.loc[self.items["item_id"].ne("000")]
        self.items.to_parquet(self.data / "items.parquet", index=False)
        self.preparation["counts"]["metadata_items"] = len(self.items)
        self.write_json("data/processed/debug/manifest.json", self.preparation)
        self.refresh_benchmark_manifest()
        with self.assertRaisesRegex(ValueError, "no metadata row"):
            load_week4_data()

    def test_category_metadata_is_required(self):
        self.items.drop(columns="category").to_parquet(self.data / "items.parquet", index=False)
        with self.assertRaisesRegex(ValueError, "contain category"):
            load_week4_data()

    def test_invalid_model_and_sampling_settings_are_rejected(self):
        changes = [
            ("seed", True), ("popularity_windows", [0]),
            ("popularity_windows", [7, 7]), ("fallback_window_days", 0),
            ("category_window_days", -1),
        ]
        for key, value in changes:
            with self.subTest(key=key, value=value):
                settings = deepcopy(self.baselines)
                settings[key] = value
                with self.assertRaises(ValueError):
                    validate_baseline_settings(settings)
        for key, value in [
            ("epochs", 0), ("learning_rate", float("nan")),
            ("l2", -1.0), ("device", "gpu"), ("device", "cuda"),
            ("seed", 2**63), ("num_threads", False),
        ]:
            with self.subTest(bpr_key=key, value=value):
                settings = deepcopy(self.baselines)
                settings["bpr"][key] = value
                with self.assertRaises(ValueError):
                    validate_baseline_settings(settings)


if __name__ == "__main__":
    unittest.main()
