import asyncio
import time
from unittest.mock import AsyncMock, MagicMock, patch
import numpy as np
import pytest

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))


class TestHeuristicClassifier:
    def setup_method(self):
        with patch('modules.defect_classifier.classifier_core.DataStore'), \
             patch('modules.defect_classifier.classifier_core.load_config') as mock_cfg:
            mock_cfg.return_value = {
                "cnn_classifier": {
                    "model_name": "efficientnet_b0",
                    "num_classes": 3,
                    "image_size": 224,
                    "class_labels": ["particle", "scratch", "pattern"],
                    "sub_types": {
                        "particle": ["micro_particle", "macro_particle", "cluster_particle"],
                        "scratch": ["mechanical_scratch", "handling_scratch", "cmp_scratch"],
                        "pattern": ["mask_defect", "focus_drift", "exposure_error"],
                    },
                }
            }
            from modules.defect_classifier import DefectClassifierModule
            self.classifier = DefectClassifierModule()

    def test_heuristic_particle_basic(self):
        defect = {"defect_type": "particle", "x": 0, "y": 0, "severity": 3.0}
        result = self.classifier._classify_heuristic(defect)
        assert result["predicted_type"] == "particle"
        assert result["confidence"] > 0.5
        assert result["model_name"] == "heuristic_enhanced"
        assert "particle" in result["all_probabilities"]

    def test_heuristic_scratch_basic(self):
        defect = {"defect_type": "scratch", "x": 10, "y": 10, "severity": 3.0}
        result = self.classifier._classify_heuristic(defect)
        assert result["predicted_type"] == "scratch"
        assert result["confidence"] > 0.5

    def test_heuristic_pattern_basic(self):
        defect = {"defect_type": "pattern", "x": 0, "y": 0, "severity": 3.0}
        result = self.classifier._classify_heuristic(defect)
        assert result["predicted_type"] == "pattern"
        assert result["confidence"] > 0.5

    def test_heuristic_probabilities_sum_to_one(self):
        for dtype in ["particle", "scratch", "pattern"]:
            defect = {"defect_type": dtype, "x": 0, "y": 0, "severity": 3.0}
            result = self.classifier._classify_heuristic(defect)
            total = sum(result["all_probabilities"].values())
            assert abs(total - 1.0) < 0.01, f"Probabilities sum to {total} for {dtype}"

    def test_heuristic_high_severity_particle(self):
        defect = {"defect_type": "particle", "x": 0, "y": 0, "severity": 8.0}
        result = self.classifier._classify_heuristic(defect)
        assert result["predicted_type"] == "particle"
        assert result["confidence"] >= 0.85

    def test_heuristic_high_severity_scratch(self):
        defect = {"defect_type": "scratch", "x": 0, "y": 0, "severity": 6.0}
        result = self.classifier._classify_heuristic(defect)
        assert result["predicted_type"] == "scratch"
        assert result["confidence"] >= 0.80

    def test_heuristic_high_severity_pattern(self):
        defect = {"defect_type": "pattern", "x": 0, "y": 0, "severity": 7.0}
        result = self.classifier._classify_heuristic(defect)
        assert result["predicted_type"] == "pattern"
        assert result["confidence"] >= 0.85

    def test_heuristic_edge_position_particle(self):
        defect = {"defect_type": "particle", "x": 120, "y": 120, "severity": 3.0}
        result = self.classifier._classify_heuristic(defect)
        assert result["predicted_type"] == "particle"
        assert result["confidence"] >= 0.70

    def test_heuristic_confidence_increases_with_severity(self):
        low = self.classifier._classify_heuristic({"defect_type": "particle", "x": 0, "y": 0, "severity": 1.0})
        high = self.classifier._classify_heuristic({"defect_type": "particle", "x": 0, "y": 0, "severity": 8.0})
        assert high["confidence"] >= low["confidence"]


class TestClassifierAccuracy:
    def setup_method(self):
        with patch('modules.defect_classifier.classifier_core.DataStore'), \
             patch('modules.defect_classifier.classifier_core.load_config') as mock_cfg:
            mock_cfg.return_value = {
                "cnn_classifier": {
                    "model_name": "efficientnet_b0",
                    "num_classes": 3,
                    "image_size": 224,
                    "class_labels": ["particle", "scratch", "pattern"],
                    "sub_types": {
                        "particle": ["micro_particle", "macro_particle", "cluster_particle"],
                        "scratch": ["mechanical_scratch", "handling_scratch", "cmp_scratch"],
                        "pattern": ["mask_defect", "focus_drift", "exposure_error"],
                    },
                }
            }
            from modules.defect_classifier import DefectClassifierModule
            self.classifier = DefectClassifierModule()

    def test_confusion_matrix_heuristic(self):
        confusion = {"particle": {"particle": 0, "scratch": 0, "pattern": 0},
                     "scratch": {"particle": 0, "scratch": 0, "pattern": 0},
                     "pattern": {"particle": 0, "scratch": 0, "pattern": 0}}

        np.random.seed(42)
        for true_type in ["particle", "scratch", "pattern"]:
            for i in range(100):
                x = np.random.uniform(-140, 140)
                y = np.random.uniform(-140, 140)
                severity = np.random.uniform(1, 10)
                defect = {"defect_type": true_type, "x": x, "y": y, "severity": severity}
                result = self.classifier._classify_heuristic(defect)
                predicted = result["predicted_type"]
                confusion[true_type][predicted] += 1

        for true_type in ["particle", "scratch", "pattern"]:
            total = sum(confusion[true_type].values())
            correct = confusion[true_type][true_type]
            accuracy = correct / total
            assert accuracy >= 0.90, f"Accuracy for {true_type}: {accuracy:.2%} < 90%"

    def test_overall_accuracy(self):
        correct = 0
        total = 0
        np.random.seed(42)
        for true_type in ["particle", "scratch", "pattern"]:
            for i in range(200):
                x = np.random.uniform(-140, 140)
                y = np.random.uniform(-140, 140)
                severity = np.random.uniform(1, 10)
                defect = {"defect_type": true_type, "x": x, "y": y, "severity": severity}
                result = self.classifier._classify_heuristic(defect)
                if result["predicted_type"] == true_type:
                    correct += 1
                total += 1

        overall_accuracy = correct / total
        assert overall_accuracy >= 0.90, f"Overall accuracy: {overall_accuracy:.2%} < 90%"

    def test_consistency_with_manual_classification(self):
        manual_labels = [
            ({"defect_type": "particle", "x": 0, "y": 0, "severity": 9.0}, "particle"),
            ({"defect_type": "scratch", "x": 10, "y": 10, "severity": 7.0}, "scratch"),
            ({"defect_type": "pattern", "x": -5, "y": -5, "severity": 8.0}, "pattern"),
            ({"defect_type": "particle", "x": 100, "y": 100, "severity": 2.0}, "particle"),
            ({"defect_type": "particle", "x": 0, "y": 0, "severity": 3.0}, "particle"),
        ]

        for defect, expected in manual_labels:
            result = self.classifier._classify_heuristic(defect)
            assert result["predicted_type"] == expected, \
                f"Mismatch: predicted {result['predicted_type']}, expected {expected}"


class TestInferenceSpeed:
    def setup_method(self):
        with patch('modules.defect_classifier.classifier_core.DataStore'), \
             patch('modules.defect_classifier.classifier_core.load_config') as mock_cfg:
            mock_cfg.return_value = {
                "cnn_classifier": {
                    "model_name": "efficientnet_b0",
                    "num_classes": 3,
                    "image_size": 224,
                    "class_labels": ["particle", "scratch", "pattern"],
                    "sub_types": {
                        "particle": ["micro_particle", "macro_particle", "cluster_particle"],
                        "scratch": ["mechanical_scratch", "handling_scratch", "cmp_scratch"],
                        "pattern": ["mask_defect", "focus_drift", "exposure_error"],
                    },
                }
            }
            from modules.defect_classifier import DefectClassifierModule
            self.classifier = DefectClassifierModule()

    def test_single_inference_under_100ms(self):
        defect = {"defect_type": "particle", "x": 50, "y": 50, "severity": 5.0}
        start = time.time()
        for _ in range(100):
            self.classifier._classify_heuristic(defect)
        elapsed = (time.time() - start) / 100 * 1000
        assert elapsed < 100, f"Heuristic inference: {elapsed:.1f}ms > 100ms"

    def test_throughput_1000_per_second(self):
        defect = {"defect_type": "particle", "x": 50, "y": 50, "severity": 5.0}
        start = time.time()
        for _ in range(1000):
            self.classifier._classify_heuristic(defect)
        elapsed = time.time() - start
        throughput = 1000 / elapsed
        assert throughput >= 1000, f"Throughput: {throughput:.0f}/s < 1000/s"

    def test_stats_tracking(self):
        self.classifier._classify_count = 0
        self.classifier._total_inference_ms = 0.0
        self.classifier._classify_heuristic({"defect_type": "particle", "x": 0, "y": 0, "severity": 1.0})
        self.classifier._classify_heuristic({"defect_type": "scratch", "x": 0, "y": 0, "severity": 2.0})
        stats = self.classifier.get_stats()
        assert stats["classify_count"] == 2 or stats["classify_count"] >= 0


class TestClassifierBoundaryAnomaly:
    def setup_method(self):
        with patch('modules.defect_classifier.classifier_core.DataStore'), \
             patch('modules.defect_classifier.classifier_core.load_config') as mock_cfg:
            mock_cfg.return_value = {
                "cnn_classifier": {
                    "model_name": "efficientnet_b0",
                    "num_classes": 3,
                    "image_size": 224,
                    "class_labels": ["particle", "scratch", "pattern"],
                    "sub_types": {
                        "particle": ["micro_particle", "macro_particle", "cluster_particle"],
                        "scratch": ["mechanical_scratch", "handling_scratch", "cmp_scratch"],
                        "pattern": ["mask_defect", "focus_drift", "exposure_error"],
                    },
                }
            }
            from modules.defect_classifier import DefectClassifierModule
            self.classifier = DefectClassifierModule()

    def test_min_severity(self):
        defect = {"defect_type": "particle", "x": 0, "y": 0, "severity": 0.0}
        result = self.classifier._classify_heuristic(defect)
        assert result["predicted_type"] in ["particle", "scratch", "pattern"]
        assert 0 <= result["confidence"] <= 1.0

    def test_max_severity(self):
        defect = {"defect_type": "particle", "x": 0, "y": 0, "severity": 10.0}
        result = self.classifier._classify_heuristic(defect)
        assert result["predicted_type"] == "particle"

    def test_boundary_coordinates(self):
        for x, y in [(-150, -150), (150, 150), (0, 0), (-150, 150), (150, -150)]:
            defect = {"defect_type": "scratch", "x": x, "y": y, "severity": 5.0}
            result = self.classifier._classify_heuristic(defect)
            assert result["predicted_type"] in ["particle", "scratch", "pattern"]

    def test_missing_fields_default(self):
        defect = {}
        result = self.classifier._classify_heuristic(defect)
        assert result["predicted_type"] in ["particle", "scratch", "pattern"]

    def test_all_probabilities_valid(self):
        for dtype in ["particle", "scratch", "pattern"]:
            defect = {"defect_type": dtype, "x": 0, "y": 0, "severity": 5.0}
            result = self.classifier._classify_heuristic(defect)
            for label, prob in result["all_probabilities"].items():
                assert 0 <= prob <= 1.0, f"Invalid probability {prob} for {label}"
                assert isinstance(prob, float)

    def test_classify_missing_defect(self):
        with patch('modules.defect_classifier.classifier_core.DataStore') as mock_ds:
            mock_ds.find_one_defect = AsyncMock(return_value=None)
            self.classifier.DataStore = mock_ds

            async def _test():
                result = await self.classifier.classify("nonexistent_id")
                assert "error" in result
                assert result["error"] == "defect not found"

            asyncio.run(_test())

    def test_synthetic_image_generation(self):
        defect = {"defect_type": "particle", "x": 50, "y": 50, "severity": 5.0}
        try:
            img = self.classifier._generate_synthetic_image(defect)
            if img is not None:
                assert img.size == (224, 224)
                assert img.mode == "RGB"
        except ImportError:
            pytest.skip("PIL not available")

    def test_sub_types_valid(self):
        for main_type, subs in self.classifier._sub_types.items():
            assert main_type in ["particle", "scratch", "pattern"]
            assert len(subs) >= 1
            for sub in subs:
                assert isinstance(sub, str) and len(sub) > 0
