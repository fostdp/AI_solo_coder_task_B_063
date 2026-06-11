import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
import numpy as np
import pytest

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))


def _make_cluster_defects(n, cx, cy, spread, defect_type="particle", severity=5.0):
    defects = []
    np.random.seed(42)
    for i in range(n):
        x = cx + np.random.normal(0, spread)
        y = cy + np.random.normal(0, spread)
        if x ** 2 + y ** 2 <= 150 ** 2:
            defects.append({"x": x, "y": y, "defect_type": defect_type, "severity": severity, "defect_id": f"D{i}"})
    return defects


class TestLayoutFeatureExtraction:
    def setup_method(self):
        from modules.hotspot_detector.layout_analyzer import extract_layout_features
        self.extract_layout_features = extract_layout_features

    def test_layout_features_structure(self):
        hotspot = {"x": 30, "y": 30, "radius": 20}
        defects = _make_cluster_defects(10, 30, 30, 5)
        features = self.extract_layout_features(hotspot, defects)
        assert "pattern_density" in features
        assert "feature_spacing" in features
        assert "edge_density_ratio" in features
        assert "severity_distribution" in features
        assert "type_diversity" in features
        assert "cluster_compactness" in features

    def test_severity_distribution_fields(self):
        hotspot = {"x": 30, "y": 30, "radius": 20}
        defects = _make_cluster_defects(10, 30, 30, 5, severity=6.0)
        features = self.extract_layout_features(hotspot, defects)
        assert "mean" in features["severity_distribution"]
        assert "std" in features["severity_distribution"]
        assert "max" in features["severity_distribution"]

    def test_empty_region_features(self):
        hotspot = {"x": 100, "y": 100, "radius": 5}
        defects = _make_cluster_defects(10, 30, 30, 5)
        features = self.extract_layout_features(hotspot, defects)
        assert features["pattern_density"] >= 0
        assert features["type_diversity"] == 0


class TestLayoutHotspotClassifier:
    def setup_method(self):
        from modules.hotspot_detector.layout_analyzer import classify_hotspot_with_layout
        self.classify_hotspot_with_layout = classify_hotspot_with_layout

    def test_low_density_low_diversity_false_positive(self):
        hotspot = {"risk_score": 0.7}
        layout_features = {
            "pattern_density": 0.01,
            "feature_spacing": 5.0,
            "edge_density_ratio": 0.2,
            "severity_distribution": {"mean": 3.0, "std": 1.0, "max": 5.0},
            "type_diversity": 1,
            "cluster_compactness": 0.1,
        }
        result = self.classify_hotspot_with_layout(hotspot, layout_features)
        assert result["layout_classification"] == "likely_false_positive"
        assert result["adjusted_risk_score"] < hotspot["risk_score"]

    def test_high_spacing_low_std_scattered_noise(self):
        hotspot = {"risk_score": 0.6}
        layout_features = {
            "pattern_density": 0.5,
            "feature_spacing": 20.0,
            "edge_density_ratio": 0.2,
            "severity_distribution": {"mean": 3.0, "std": 0.3, "max": 4.0},
            "type_diversity": 2,
            "cluster_compactness": 0.2,
        }
        result = self.classify_hotspot_with_layout(hotspot, layout_features)
        assert result["layout_classification"] == "scattered_noise"
        assert result["adjusted_risk_score"] < hotspot["risk_score"]

    def test_high_edge_density_edge_artifact(self):
        hotspot = {"risk_score": 0.5}
        layout_features = {
            "pattern_density": 0.5,
            "feature_spacing": 8.0,
            "edge_density_ratio": 0.9,
            "severity_distribution": {"mean": 4.0, "std": 1.5, "max": 7.0},
            "type_diversity": 2,
            "cluster_compactness": 0.3,
        }
        result = self.classify_hotspot_with_layout(hotspot, layout_features)
        assert result["layout_classification"] == "edge_artifact"
        assert result["adjusted_risk_score"] < hotspot["risk_score"]

    def test_normal_hotspot_confirmed(self):
        hotspot = {"risk_score": 0.9}
        layout_features = {
            "pattern_density": 0.8,
            "feature_spacing": 5.0,
            "edge_density_ratio": 0.2,
            "severity_distribution": {"mean": 6.0, "std": 2.0, "max": 9.0},
            "type_diversity": 2,
            "cluster_compactness": 0.5,
        }
        result = self.classify_hotspot_with_layout(hotspot, layout_features)
        assert result["layout_classification"] == "confirmed_hotspot"
        assert result["adjusted_risk_score"] == hotspot["risk_score"]

    def test_false_positive_counter_incremented(self):
        from modules.hotspot_detector import layout_analyzer
        initial = layout_analyzer._false_positive_count
        hotspot = {"risk_score": 0.7}
        layout_features = {
            "pattern_density": 0.01,
            "feature_spacing": 5.0,
            "edge_density_ratio": 0.2,
            "severity_distribution": {"mean": 3.0, "std": 1.0, "max": 5.0},
            "type_diversity": 1,
            "cluster_compactness": 0.1,
        }
        self.classify_hotspot_with_layout(hotspot, layout_features)
        assert layout_analyzer._false_positive_count == initial + 1


class TestLayoutInDetect:
    def setup_method(self):
        with patch('modules.hotspot_detector.detector_core.DataStore') as mock_ds, \
             patch('modules.hotspot_detector.detector_core.load_config') as mock_cfg:
            mock_cfg.return_value = {
                "hotspot_detector": {
                    "model_type": "geometric_ml_hybrid",
                    "geometric": {"min_feature_spacing": 5.0, "dense_area_threshold": 0.6, "edge_proximity_threshold": 20.0},
                    "ml": {"model_path": "hotspot_model.pkl", "feature_radius": 30.0, "confidence_threshold": 0.7},
                    "layout": {"enabled": True, "min_pattern_density": 0.3, "max_feature_spacing": 15.0},
                    "risk_levels": {"high": 0.8, "medium": 0.5, "low": 0.0},
                }
            }
            mock_ds.is_db.return_value = False
            from modules.hotspot_detector import HotspotDetectorModule
            self.detector = HotspotDetectorModule()
            self.detector.DataStore = mock_ds

    def test_detect_includes_layout_classification(self):
        defects = _make_cluster_defects(20, 40, 40, 5, "pattern", 7.0)
        with patch.object(self.detector.DataStore, 'find_defects', new_callable=AsyncMock, return_value=defects):
            async def _test():
                result = await self.detector.detect("W001")
                for hs in result["hotspot_regions"]:
                    assert "layout_classification" in hs
            asyncio.run(_test())

    def test_layout_disabled_skips_classification(self):
        self.detector._layout_enabled = False
        defects = _make_cluster_defects(20, 40, 40, 5, "pattern", 7.0)
        with patch.object(self.detector.DataStore, 'find_defects', new_callable=AsyncMock, return_value=defects):
            async def _test():
                result = await self.detector.detect("W001")
                for hs in result["hotspot_regions"]:
                    assert hs.get("layout_classification") is None
            asyncio.run(_test())


class TestLayoutStats:
    def setup_method(self):
        with patch('modules.hotspot_detector.detector_core.DataStore'), \
             patch('modules.hotspot_detector.detector_core.load_config') as mock_cfg:
            mock_cfg.return_value = {
                "hotspot_detector": {
                    "model_type": "geometric_ml_hybrid",
                    "geometric": {"min_feature_spacing": 5.0, "dense_area_threshold": 0.6, "edge_proximity_threshold": 20.0},
                    "ml": {"model_path": "hotspot_model.pkl", "feature_radius": 30.0, "confidence_threshold": 0.7},
                    "layout": {"enabled": True, "min_pattern_density": 0.3, "max_feature_spacing": 15.0},
                    "risk_levels": {"high": 0.8, "medium": 0.5, "low": 0.0},
                }
            }
            from modules.hotspot_detector import HotspotDetectorModule
            self.detector = HotspotDetectorModule()

    def test_get_layout_stats(self):
        stats = self.detector.get_layout_stats()
        assert "layout_enabled" in stats
        assert "false_positive_reduction_count" in stats
        assert "min_pattern_density" in stats
        assert "max_feature_spacing" in stats

    def test_layout_in_get_stats(self):
        stats = self.detector.get_stats()
        assert "layout_enabled" in stats
        assert "false_positive_reduction_count" in stats
