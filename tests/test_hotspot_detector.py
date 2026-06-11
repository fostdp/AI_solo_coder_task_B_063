import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
import numpy as np
import pytest

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))


def _make_defects_cluster(n, cx, cy, spread, defect_type="particle", severity=5.0):
    defects = []
    np.random.seed(42)
    for i in range(n):
        x = cx + np.random.normal(0, spread)
        y = cy + np.random.normal(0, spread)
        if x ** 2 + y ** 2 <= 150 ** 2:
            defects.append({"x": x, "y": y, "defect_type": defect_type, "severity": severity, "defect_id": f"D{i}"})
    return defects


def _make_edge_defects(n, defect_type="particle", severity=5.0):
    defects = []
    np.random.seed(42)
    for i in range(n):
        angle = np.random.uniform(0, 2 * np.pi)
        r = np.random.uniform(135, 148)
        x = r * np.cos(angle)
        y = r * np.sin(angle)
        defects.append({"x": x, "y": y, "defect_type": defect_type, "severity": severity, "defect_id": f"DE{i}"})
    return defects


def _make_scattered_defects(n, defect_type="particle", severity=3.0):
    defects = []
    np.random.seed(42)
    for i in range(n):
        r = 140 * np.sqrt(np.random.random())
        theta = np.random.uniform(0, 2 * np.pi)
        x = r * np.cos(theta)
        y = r * np.sin(theta)
        defects.append({"x": x, "y": y, "defect_type": defect_type, "severity": severity, "defect_id": f"DS{i}"})
    return defects


class TestHotspotRecallPrecision:
    def setup_method(self):
        with patch('modules.hotspot_detector.detector_core.DataStore'), \
             patch('modules.hotspot_detector.detector_core.load_config') as mock_cfg:
            mock_cfg.return_value = {
                "hotspot_detector": {
                    "model_type": "geometric_ml_hybrid",
                    "geometric": {
                        "min_feature_spacing": 5.0,
                        "dense_area_threshold": 0.6,
                        "edge_proximity_threshold": 20.0,
                    },
                    "ml": {"model_path": "hotspot_model.pkl", "feature_radius": 30.0, "confidence_threshold": 0.7},
                    "risk_levels": {"high": 0.8, "medium": 0.5, "low": 0.0},
                }
            }
            from modules.hotspot_detector import HotspotDetectorModule
            self.detector = HotspotDetectorModule()

    def test_clustered_defects_detected(self):
        defects = _make_defects_cluster(15, 30, 30, 8, "particle", 5.0)
        hotspots = self.detector._geometric_detection(defects)
        assert len(hotspots) >= 1, "Should detect at least one cluster"

    def test_multiple_clusters_detected(self):
        defects = _make_defects_cluster(10, 50, 50, 5, "particle", 5.0)
        defects += _make_defects_cluster(10, -60, -60, 5, "scratch", 5.0)
        hotspots = self.detector._geometric_detection(defects)
        assert len(hotspots) >= 1

    def test_scattered_defects_no_false_hotspot(self):
        defects = _make_scattered_defects(10, "particle", 2.0)
        hotspots = self.detector._geometric_detection(defects)
        assert len(hotspots) <= 1

    def test_recall_with_known_clusters(self):
        total_known = 0
        total_detected = 0
        for cx, cy in [(60, 60), (-70, 30), (0, -80)]:
            defects = _make_defects_cluster(15, cx, cy, 6, "particle", 6.0)
            hotspots = self.detector._geometric_detection(defects)
            total_known += 1
            for hs in hotspots:
                dist = np.sqrt((hs["x"] - cx) ** 2 + (hs["y"] - cy) ** 2)
                if dist < 40:
                    total_detected += 1
                    break

        recall = total_detected / total_known
        assert recall >= 0.8, f"Recall {recall:.0%} < 80%"

    def test_precision_no_ghost_hotspots(self):
        defects = _make_scattered_defects(5, "particle", 1.0)
        hotspots = self.detector._geometric_detection(defects)
        assert len(hotspots) == 0, f"False positive hotspots: {len(hotspots)} for 5 scattered defects"

    def test_edge_defects_detected(self):
        defects = _make_edge_defects(8, "particle", 5.0)
        hotspots = self.detector._geometric_detection(defects)
        edge_hotspots = [h for h in hotspots if h["pattern_type"] == "edge_proximity"]
        assert len(edge_hotspots) >= 1, "Should detect edge proximity zone"


class TestHotspotRiskClassification:
    def setup_method(self):
        with patch('modules.hotspot_detector.detector_core.DataStore'), \
             patch('modules.hotspot_detector.detector_core.load_config') as mock_cfg:
            mock_cfg.return_value = {
                "hotspot_detector": {
                    "model_type": "geometric_ml_hybrid",
                    "geometric": {"min_feature_spacing": 5.0, "dense_area_threshold": 0.6, "edge_proximity_threshold": 20.0},
                    "ml": {"model_path": "hotspot_model.pkl", "feature_radius": 30.0, "confidence_threshold": 0.7},
                    "risk_levels": {"high": 0.8, "medium": 0.5, "low": 0.0},
                }
            }
            from modules.hotspot_detector import HotspotDetectorModule
            self.detector = HotspotDetectorModule()

    def test_high_risk_classification(self):
        assert self.detector._classify_risk(0.9) == "high"
        assert self.detector._classify_risk(0.8) == "high"

    def test_medium_risk_classification(self):
        assert self.detector._classify_risk(0.6) == "medium"
        assert self.detector._classify_risk(0.5) == "medium"

    def test_low_risk_classification(self):
        assert self.detector._classify_risk(0.3) == "low"
        assert self.detector._classify_risk(0.0) == "low"

    def test_hotspot_annotation_accuracy(self):
        defects = _make_defects_cluster(20, 40, 40, 5, "pattern", 7.0)
        hotspots = self.detector._geometric_detection(defects)
        for hs in hotspots:
            assert "region_id" in hs
            assert "x" in hs
            assert "y" in hs
            assert "radius" in hs
            assert "risk_score" in hs
            assert "pattern_type" in hs
            assert "description" in hs
            assert hs["radius"] > 0
            assert 0 <= hs["risk_score"] <= 1.0

    def test_pattern_type_mapping(self):
        defects_p = _make_defects_cluster(10, 30, 30, 5, "particle", 5.0)
        defects_s = _make_defects_cluster(10, -30, -30, 5, "scratch", 5.0)
        defects_pt = _make_defects_cluster(10, 0, 60, 5, "pattern", 5.0)
        all_defects = defects_p + defects_s + defects_pt

        hotspots = self.detector._geometric_detection(all_defects)
        pattern_types = {hs["pattern_type"] for hs in hotspots}
        assert len(pattern_types) > 0

        valid_patterns = {"contamination_zone", "mechanical_damage_zone", "lithography_hotspot", "edge_proximity"}
        for pt in pattern_types:
            assert pt in valid_patterns, f"Unknown pattern type: {pt}"


class TestOPCCorrectionEffect:
    def setup_method(self):
        with patch('modules.hotspot_detector.detector_core.DataStore'), \
             patch('modules.hotspot_detector.detector_core.load_config') as mock_cfg:
            mock_cfg.return_value = {
                "hotspot_detector": {
                    "model_type": "geometric_ml_hybrid",
                    "geometric": {"min_feature_spacing": 5.0, "dense_area_threshold": 0.6, "edge_proximity_threshold": 20.0},
                    "ml": {"model_path": "hotspot_model.pkl", "feature_radius": 30.0, "confidence_threshold": 0.7},
                    "risk_levels": {"high": 0.8, "medium": 0.5, "low": 0.0},
                }
            }
            from modules.hotspot_detector import HotspotDetectorModule
            self.detector = HotspotDetectorModule()

    def test_opc_correction_reduces_hotspots(self):
        defects_before = _make_defects_cluster(20, 50, 50, 8, "pattern", 7.0)
        hotspots_before = self.detector._geometric_detection(defects_before)

        defects_after_opc = _make_scattered_defects(5, "pattern", 2.0)
        hotspots_after = self.detector._geometric_detection(defects_after_opc)

        assert len(hotspots_after) <= len(hotspots_before), \
            "OPC correction should reduce hotspot count"

    def test_opc_reduces_risk_scores(self):
        defects_dense = _make_defects_cluster(25, 0, 0, 5, "pattern", 8.0)
        hotspots_dense = self.detector._geometric_detection(defects_dense)
        max_risk_dense = max((h["risk_score"] for h in hotspots_dense), default=0)

        defects_sparse = _make_scattered_defects(5, "pattern", 2.0)
        hotspots_sparse = self.detector._geometric_detection(defects_sparse)
        max_risk_sparse = max((h["risk_score"] for h in hotspots_sparse), default=0)

        assert max_risk_sparse <= max_risk_dense, \
            "OPC-corrected sparse defects should have lower risk scores"


class TestHotspotMergeAndFeatures:
    def setup_method(self):
        with patch('modules.hotspot_detector.detector_core.DataStore'), \
             patch('modules.hotspot_detector.detector_core.load_config') as mock_cfg:
            mock_cfg.return_value = {
                "hotspot_detector": {
                    "model_type": "geometric_ml_hybrid",
                    "geometric": {"min_feature_spacing": 5.0, "dense_area_threshold": 0.6, "edge_proximity_threshold": 20.0},
                    "ml": {"model_path": "hotspot_model.pkl", "feature_radius": 30.0, "confidence_threshold": 0.7},
                    "risk_levels": {"high": 0.8, "medium": 0.5, "low": 0.0},
                }
            }
            from modules.hotspot_detector import HotspotDetectorModule
            self.detector = HotspotDetectorModule()

    def test_merge_deduplicates_close_hotspots(self):
        geo = [{"x": 50.0, "y": 50.0, "radius": 20.0, "risk_score": 0.9}]
        ml = [{"x": 55.0, "y": 55.0, "radius": 15.0, "risk_score": 0.85}]
        merged = self.detector._merge_hotspots(geo, ml)
        assert len(merged) == 1, "Should deduplicate overlapping hotspots"

    def test_merge_keeps_distant_hotspots(self):
        geo = [{"x": 50.0, "y": 50.0, "radius": 20.0, "risk_score": 0.9}]
        ml = [{"x": -80.0, "y": -80.0, "radius": 15.0, "risk_score": 0.85}]
        merged = self.detector._merge_hotspots(geo, ml)
        assert len(merged) == 2, "Should keep distant hotspots"

    def test_cell_feature_extraction(self):
        grid = np.zeros((30, 30))
        grid[15][15] = 10.0
        grid[14][15] = 5.0
        grid[15][14] = 3.0
        features = self.detector._extract_cell_features(grid, 15, 15)
        assert len(features) == 12
        assert features[0] == 10.0
        assert features[1] == 5.0
        assert features[2] == 0.0
        assert features[3] == 3.0

    def test_ml_detection_no_model(self):
        self.detector._ml_model = None
        result = self.detector._ml_detection([{"x": 0, "y": 0, "defect_type": "particle", "severity": 5.0}])
        assert result == []


class TestHotspotBoundaryAnomaly:
    def setup_method(self):
        with patch('modules.hotspot_detector.detector_core.DataStore'), \
             patch('modules.hotspot_detector.detector_core.load_config') as mock_cfg:
            mock_cfg.return_value = {
                "hotspot_detector": {
                    "model_type": "geometric_ml_hybrid",
                    "geometric": {"min_feature_spacing": 5.0, "dense_area_threshold": 0.6, "edge_proximity_threshold": 20.0},
                    "ml": {"model_path": "hotspot_model.pkl", "feature_radius": 30.0, "confidence_threshold": 0.7},
                    "risk_levels": {"high": 0.8, "medium": 0.5, "low": 0.0},
                }
            }
            from modules.hotspot_detector import HotspotDetectorModule
            self.detector = HotspotDetectorModule()

    def test_empty_defects(self):
        result = self.detector._geometric_detection([])
        assert result == []

    def test_single_defect(self):
        result = self.detector._geometric_detection([{"x": 0, "y": 0, "defect_type": "particle", "severity": 5.0}])
        assert isinstance(result, list)

    def test_two_defects(self):
        result = self.detector._geometric_detection([
            {"x": 0, "y": 0, "defect_type": "particle", "severity": 5.0},
            {"x": 5, "y": 5, "defect_type": "particle", "severity": 5.0},
        ])
        assert isinstance(result, list)

    def test_defects_at_wafer_boundary(self):
        defects = []
        for angle in np.linspace(0, 2 * np.pi, 20):
            x = 148 * np.cos(angle)
            y = 148 * np.sin(angle)
            defects.append({"x": x, "y": y, "defect_type": "particle", "severity": 5.0})
        result = self.detector._geometric_detection(defects)
        assert isinstance(result, list)

    def test_missing_coordinates_default_zero(self):
        defects = [{"defect_type": "particle", "severity": 5.0}]
        result = self.detector._geometric_detection(defects)
        assert isinstance(result, list)

    def test_detect_async_with_mock(self):
        with patch('modules.hotspot_detector.detector_core.DataStore') as mock_ds:
            mock_ds.find_defects = AsyncMock(return_value=_make_defects_cluster(10, 30, 30, 5))
            mock_ds.is_db.return_value = False
            self.detector.DataStore = mock_ds

            async def _test():
                result = await self.detector.detect("WAFER001")
                assert "wafer_id" in result
                assert "hotspot_regions" in result
                assert "total_hotspots" in result
                assert "high_risk_count" in result
                assert "model_used" in result

            asyncio.run(_test())

    def test_stats_returns_dict(self):
        stats = self.detector.get_stats()
        assert isinstance(stats, dict)
        assert "model_type" in stats
        assert "ml_model_loaded" in stats
        assert "detection_count" in stats
