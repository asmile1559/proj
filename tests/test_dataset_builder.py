from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from proj.cli import main
from proj.dataset.builder import BuildConfig, build_pairs
from proj.dataset.loader import PairFilter, load_pairs
from proj.dataset.schema import PairCategory
from proj.dataset.seed_loader import load_seeds
from proj.dataset.validators import validate_pairs, validate_seeds
from proj.stage1.config import Stage1ExperimentConfig
from proj.stage1.runner import generate_replay, run_stage1_analysis
from proj.stage1.transformers_backend import _load_causal_lm, _normalize_past_key_values


class DatasetBuilderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.project_root = Path(__file__).resolve().parent.parent
        self.seed_file = self.project_root / "data/seeds/bootstrap_seeds.jsonl"

    def test_bootstrap_seeds_generate_all_pair_categories(self) -> None:
        seeds = load_seeds(self.seed_file)
        validate_seeds(seeds)
        pairs = build_pairs(seeds, BuildConfig(semantic_far_per_seed=2))
        validate_pairs(pairs)

        categories = {pair.category.value for pair in pairs}
        self.assertEqual(categories, {"exact_match", "semantic_near", "semantic_far"})

    def test_semantic_far_pairs_are_balanced_across_candidate_intents(self) -> None:
        seeds = load_seeds(self.seed_file)
        pairs = build_pairs(seeds, BuildConfig(semantic_far_per_seed=2))

        far_pairs = [pair for pair in pairs if pair.category is PairCategory.SEMANTIC_FAR]
        bfs_pairs = [pair for pair in far_pairs if pair.q_seed_id == "code-bfs-001"]
        candidate_intents = {pair.c_intent_id for pair in bfs_pairs}

        self.assertEqual(len(bfs_pairs), 2)
        self.assertEqual(len(candidate_intents), 2)
        self.assertTrue(
            {pair.candidate_distance_label for pair in bfs_pairs}.issubset(
                {
                    "different_intent_same_task_type",
                    "different_intent_different_task_type",
                }
            )
        )

    def test_pair_loader_filters_by_category(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "dataset"
            main([
                "build",
                "--seed-file",
                str(self.seed_file),
                "--output-dir",
                str(output_dir),
            ])
            exact_pairs = load_pairs(
                output_dir / "pairs.jsonl",
                PairFilter(categories={"exact_match"}),
            )
            self.assertTrue(exact_pairs)
            self.assertTrue(all(pair.category.value == "exact_match" for pair in exact_pairs))

    def test_stage1_analysis_pipeline_outputs_summary(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_dir = Path(temp_dir) / "dataset"
            replay_file = Path(temp_dir) / "replay" / "records.jsonl"
            analysis_dir = Path(temp_dir) / "analysis"

            main([
                "build",
                "--seed-file",
                str(self.seed_file),
                "--output-dir",
                str(dataset_dir),
            ])

            config = Stage1ExperimentConfig(
                backend="synthetic",
                pairs_file=str(dataset_dir / "pairs.jsonl"),
                replay_file=str(replay_file),
                output_dir=str(analysis_dir),
                layer_count=3,
                vector_size=6,
            )
            replay_count = generate_replay(config)
            result = run_stage1_analysis(config)

            self.assertGreater(replay_count, 0)
            self.assertEqual(result.summary["selected_pair_count"], replay_count)
            self.assertEqual(result.summary["missing_replay_count"], 0)
            self.assertEqual(result.summary["counts_by_backend"], {"synthetic": replay_count})
            self.assertTrue((analysis_dir / "summary.json").exists())
            self.assertTrue((analysis_dir / "pair_metrics.jsonl").exists())
            self.assertTrue((analysis_dir / "report.md").exists())
            self.assertTrue((analysis_dir / "stage1_conclusion.md").exists())
            self.assertTrue((analysis_dir / "kv_match_report.md").exists())
            self.assertTrue((analysis_dir / "casebook_success_failure.md").exists())
            self.assertTrue((analysis_dir / "failure_attribution_report.md").exists())
            self.assertTrue((analysis_dir / "visualizations" / "index.html").exists())
            self.assertTrue(
                (analysis_dir / "visualizations" / "category_quality_overview.png").exists()
            )
            self.assertTrue(
                (
                    analysis_dir
                    / "visualizations"
                    / "substitution_score_distribution_by_category.png"
                ).exists()
            )
            self.assertTrue(
                (analysis_dir / "visualizations" / "task_type_metric_heatmap.png").exists()
            )
            self.assertTrue(
                (
                    analysis_dir
                    / "visualizations"
                    / "hidden_vs_text_similarity_scatter.png"
                ).exists()
            )
            self.assertTrue(
                (analysis_dir / "visualizations" / "metric_correlation_matrix.png").exists()
            )

            summary = json.loads((analysis_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertIn("metrics_by_category", summary)
            self.assertIn("exact_match", summary["metrics_by_category"])
            self.assertIn("semantic_near", summary["metrics_by_category"])
            self.assertIn("semantic_far", summary["metrics_by_category"])
            self.assertEqual(summary["counts_by_provenance"], {"synthetic": replay_count})
            self.assertIn("visualization_files", summary)
            self.assertIn("visualizations/index.html", summary["visualization_files"])
            self.assertIn(
                "visualizations/substitution_score_distribution_by_category.png",
                summary["visualization_files"],
            )
            self.assertIn(
                "visualizations/task_type_metric_heatmap.png",
                summary["visualization_files"],
            )
            self.assertIn(
                "visualizations/hidden_vs_text_similarity_scatter.png",
                summary["visualization_files"],
            )
            self.assertIn(
                "visualizations/metric_correlation_matrix.png",
                summary["visualization_files"],
            )
            self.assertIn("p0_artifact_files", summary)
            self.assertIn("stage1_conclusion.md", summary["p0_artifact_files"])
            self.assertIn("kv_match_report.md", summary["p0_artifact_files"])
            self.assertIn("casebook_success_failure.md", summary["p0_artifact_files"])
            self.assertIn("failure_attribution_report.md", summary["p0_artifact_files"])

            conclusion = (analysis_dir / "stage1_conclusion.md").read_text(encoding="utf-8")
            self.assertIn("Stage-1 初步结论", conclusion)
            self.assertIn("B 类（语义相近）", conclusion)

    def test_stage1_analysis_respects_max_pairs_limit(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_dir = Path(temp_dir) / "dataset"
            replay_file = Path(temp_dir) / "replay" / "records.jsonl"
            analysis_dir = Path(temp_dir) / "analysis"

            main([
                "build",
                "--seed-file",
                str(self.seed_file),
                "--output-dir",
                str(dataset_dir),
            ])

            config = Stage1ExperimentConfig(
                backend="synthetic",
                pairs_file=str(dataset_dir / "pairs.jsonl"),
                replay_file=str(replay_file),
                output_dir=str(analysis_dir),
                layer_count=3,
                vector_size=6,
                max_pairs=5,
            )
            replay_count = generate_replay(config)
            result = run_stage1_analysis(config)

            self.assertEqual(replay_count, 5)
            self.assertEqual(result.summary["selected_pair_count"], 5)
            self.assertEqual(result.summary["analyzed_pair_count"], 5)
            self.assertEqual(result.summary["missing_replay_count"], 0)

    def test_load_causal_lm_prefers_dtype_and_enables_eager_attention(self) -> None:
        calls: list[dict[str, object]] = []

        class FakeConfig:
            _attn_implementation = "sdpa"

        class FakeModel:
            def __init__(self) -> None:
                self.config = FakeConfig()

        class FakeAutoModel:
            @staticmethod
            def from_pretrained(model_name_or_path: str, **kwargs: object) -> FakeModel:
                calls.append({"model_name_or_path": model_name_or_path, **kwargs})
                return FakeModel()

        model = _load_causal_lm(
            FakeAutoModel,
            model_name_or_path="fake/model",
            dtype="bf16",
            trust_remote_code=False,
            cache_dir=None,
            collect_attentions=True,
        )

        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["dtype"], "bf16")
        self.assertEqual(calls[0]["attn_implementation"], "eager")
        self.assertEqual(model.config._attn_implementation, "eager")

    def test_load_causal_lm_falls_back_for_older_transformers_keywords(self) -> None:
        calls: list[dict[str, object]] = []

        class FakeConfig:
            _attn_implementation = "sdpa"

        class FakeModel:
            def __init__(self) -> None:
                self.config = FakeConfig()

        class FakeAutoModel:
            @staticmethod
            def from_pretrained(model_name_or_path: str, **kwargs: object) -> FakeModel:
                calls.append({"model_name_or_path": model_name_or_path, **kwargs})
                if "dtype" in kwargs:
                    raise TypeError("from_pretrained() got an unexpected keyword argument 'dtype'")
                if "attn_implementation" in kwargs:
                    raise TypeError(
                        "from_pretrained() got an unexpected keyword argument 'attn_implementation'"
                    )
                return FakeModel()

        model = _load_causal_lm(
            FakeAutoModel,
            model_name_or_path="fake/model",
            dtype="bf16",
            trust_remote_code=False,
            cache_dir=None,
            collect_attentions=True,
        )

        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[0]["dtype"], "bf16")
        self.assertEqual(calls[1]["torch_dtype"], "bf16")
        self.assertEqual(calls[1]["attn_implementation"], "eager")
        self.assertEqual(calls[2]["torch_dtype"], "bf16")
        self.assertNotIn("attn_implementation", calls[2])
        self.assertEqual(model.config._attn_implementation, "eager")

    def test_stage1_config_supports_transformers_backend(self) -> None:
        config = Stage1ExperimentConfig.from_dict(
            {
                "backend": "transformers",
                "model_name_or_path": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                "device": "cuda",
                "torch_dtype": "bfloat16",
                "max_pairs": 4,
            }
        )
        self.assertEqual(config.backend, "transformers")
        self.assertEqual(config.model_name_or_path, "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
        self.assertEqual(config.device, "cuda")
        self.assertEqual(config.torch_dtype, "bfloat16")
        self.assertEqual(config.max_pairs, 4)

    def test_cli_build_writes_manifest_and_pairs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "generated"
            exit_code = main(
                [
                    "build",
                    "--seed-file",
                    str(self.seed_file),
                    "--output-dir",
                    str(output_dir),
                    "--semantic-far-per-seed",
                    "1",
                ]
            )
            self.assertEqual(exit_code, 0)
            self.assertTrue((output_dir / "pairs.jsonl").exists())
            self.assertTrue((output_dir / "manifest.json").exists())

            manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["semantic_far_per_seed"], 1)
            self.assertGreater(manifest["pair_count"], 0)

            first_pair = json.loads((output_dir / "pairs.jsonl").read_text(encoding="utf-8").splitlines()[0])
            self.assertIn("q_variant_role", first_pair)
            self.assertIn("c_variant_role", first_pair)
            self.assertIn("q_risk_tags", first_pair)
            self.assertIn("c_risk_tags", first_pair)
            self.assertIn("candidate_distance_label", first_pair)

    def test_normalize_past_key_values_supports_dynamic_cache_layers(self) -> None:
        class FakeLayer:
            def __init__(self, keys: object, values: object) -> None:
                self.keys = keys
                self.values = values

        class FakeDynamicCache:
            def __init__(self, layers: list[object]) -> None:
                self.layers = layers

        cache = FakeDynamicCache([
            FakeLayer("qk0", "qv0"),
            FakeLayer("qk1", "qv1"),
        ])

        self.assertEqual(
            _normalize_past_key_values(cache),
            [("qk0", "qv0"), ("qk1", "qv1")],
        )

    def test_normalize_past_key_values_accepts_three_item_cache_entries(self) -> None:
        cache_entries = [
            ("k0", "v0", "ignored"),
            ("k1", "v1", "ignored"),
        ]

        self.assertEqual(
            _normalize_past_key_values(cache_entries),
            [("k0", "v0"), ("k1", "v1")],
        )


if __name__ == "__main__":
    unittest.main()
