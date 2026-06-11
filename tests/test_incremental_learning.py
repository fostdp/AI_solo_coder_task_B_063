import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
import numpy as np
import pytest

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))


class TestNovelDefectDetection:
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

    def test_low_confidence_is_novel(self):
        result = {"predicted_type": "particle", "confidence": 0.45}
        assert self.classifier._detect_novel_defect(result) == True

    def test_high_confidence_not_novel(self):
        result = {"predicted_type": "particle", "confidence": 0.85}
        assert self.classifier._detect_novel_defect(result) == False

    def test_unknown_type_is_novel(self):
        result = {"predicted_type": "contamination", "confidence": 0.75}
        assert self.classifier._detect_novel_defect(result) == True

    def test_boundary_confidence_0_6(self):
        result = {"predicted_type": "particle", "confidence": 0.6}
        assert self.classifier._detect_novel_defect(result) == False

    def test_heuristic_unknown_type_produces_novel(self):
        defect = {"defect_type": "contamination", "x": 0, "y": 0, "severity": 3.0}
        result = self.classifier._classify_heuristic(defect)
        is_novel = self.classifier._detect_novel_defect(result)
        assert is_novel == True

    def test_known_type_high_confidence_not_novel(self):
        defect = {"defect_type": "particle", "x": 0, "y": 0, "severity": 8.0}
        result = self.classifier._classify_heuristic(defect)
        is_novel = self.classifier._detect_novel_defect(result)
        assert is_novel == False


class TestIncrementalLearning:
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

    def test_incremental_learn_adds_new_type(self):
        self.classifier._feedback_buffer = [
            {"correct_type": "contamination"},
            {"correct_type": "contamination"},
            {"correct_type": "contamination"},
            {"correct_type": "contamination"},
            {"correct_type": "contamination"},
        ]
        result = self.classifier._incremental_learn()
        assert "contamination" in result["new_types_added"]
        assert "contamination" in self.classifier._class_labels
        assert self.classifier._num_classes == 4
        assert len(self.classifier._feedback_buffer) == 0

    def test_incremental_learn_adds_subtypes(self):
        self.classifier._feedback_buffer = [
            {"correct_type": "contamination"},
        ]
        self.classifier._incremental_learn()
        assert "contamination" in self.classifier._sub_types
        assert len(self.classifier._sub_types["contamination"]) >= 2

    def test_incremental_learn_no_new_types(self):
        self.classifier._feedback_buffer = [
            {"correct_type": "particle"},
            {"correct_type": "scratch"},
        ]
        result = self.classifier._incremental_learn()
        assert result["new_types_added"] == []
        assert self.classifier._num_classes == 3

    def test_classify_new_type_after_learning(self):
        self.classifier._feedback_buffer = [
            {"correct_type": "contamination"},
        ]
        self.classifier._incremental_learn()
        defect = {"defect_type": "contamination", "x": 0, "y": 0, "severity": 3.0}
        result = self.classifier._classify_heuristic(defect)
        assert result["predicted_type"] == "contamination"
        assert "contamination" in result["all_probabilities"]

    def test_multiple_new_types_added(self):
        self.classifier._feedback_buffer = [
            {"correct_type": "contamination"},
            {"correct_type": "deposition"},
        ]
        result = self.classifier._incremental_learn()
        assert len(result["new_types_added"]) == 2
        assert self.classifier._num_classes == 5


class TestFeedbackSubmission:
    def setup_method(self):
        with patch('modules.defect_classifier.classifier_core.DataStore') as mock_ds, \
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
            mock_ds.is_db.return_value = False
            mock_ds.find_one = AsyncMock(return_value=None)
            from modules.defect_classifier import DefectClassifierModule
            self.classifier = DefectClassifierModule()

    def test_submit_feedback_stores_in_buffer(self):
        async def _test():
            result = await self.classifier.submit_feedback("D001", "particle")
            assert result["defect_id"] == "D001"
            assert result["correct_type"] == "particle"
            assert self.classifier._feedback_count == 1
            assert len(self.classifier._feedback_buffer) == 1
        asyncio.run(_test())

    def test_submit_feedback_triggers_learn_at_5(self):
        async def _test():
            for i in range(4):
                await self.classifier.submit_feedback(f"D{i}", "particle")
            assert len(self.classifier._feedback_buffer) == 4
            await self.classifier.submit_feedback("D4", "contamination")
            assert len(self.classifier._feedback_buffer) == 0
            assert "contamination" in self.classifier._class_labels
        asyncio.run(_test())

    def test_feedback_stats(self):
        self.classifier._feedback_count = 10
        self.classifier._feedback_buffer = [{"correct_type": "x"}] * 3
        stats = self.classifier.get_feedback_stats()
        assert stats["feedback_count"] == 10
        assert stats["buffer_size"] == 3
        assert len(stats["class_labels"]) == 3

    def test_feedback_stats_in_get_stats(self):
        stats = self.classifier.get_stats()
        assert "feedback_count" in stats
        assert "class_labels" in stats
        assert isinstance(stats["class_labels"], list)


class TestClassifierDynamicLabels:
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

    def test_dynamic_probs_sum_to_one(self):
        self.classifier._feedback_buffer = [{"correct_type": "contamination"}]
        self.classifier._incremental_learn()
        defect = {"defect_type": "contamination", "x": 0, "y": 0, "severity": 3.0}
        result = self.classifier._classify_heuristic(defect)
        total = sum(result["all_probabilities"].values())
        assert abs(total - 1.0) < 0.01

    def test_all_dynamic_labels_in_probs(self):
        self.classifier._feedback_buffer = [{"correct_type": "contamination"}]
        self.classifier._incremental_learn()
        defect = {"defect_type": "contamination", "x": 0, "y": 0, "severity": 3.0}
        result = self.classifier._classify_heuristic(defect)
        for label in self.classifier._class_labels:
            assert label in result["all_probabilities"]
