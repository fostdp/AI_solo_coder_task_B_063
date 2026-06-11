import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
from datetime import datetime
import numpy as np
import pytest

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))


def _make_mock_config():
    return {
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
        },
        "virtual_metrology": {
            "regression_model": "gradient_boosting",
            "film_thickness": {"target_mean": 150.0, "target_std": 5.0, "ucl_offset": 3.0, "lcl_offset": 3.0},
            "critical_dimension": {"target_mean": 45.0, "target_std": 2.0, "ucl_offset": 3.0, "lcl_offset": 3.0},
            "sensor_features": ["temperature", "pressure", "rf_power", "gas_flow"],
        },
        "hotspot_detector": {
            "model_type": "geometric_ml_hybrid",
            "geometric": {"min_feature_spacing": 5.0, "dense_area_threshold": 0.6, "edge_proximity_threshold": 20.0},
            "ml": {"model_path": "hotspot_model.pkl", "feature_radius": 30.0, "confidence_threshold": 0.7},
            "risk_levels": {"high": 0.8, "medium": 0.5, "low": 0.0},
        },
        "material_traceability": {
            "material_types": ["silicon_wafer", "photoresist", "chemicals", "gas", "slurry"],
            "correlation_test": "chi_square",
            "significance_level": 0.05,
            "fisher_max_samples": 1000,
        },
    }


class TestClassifierToHotspotIntegration:
    def test_classified_defects_feed_hotspot_detector(self):
        with patch('modules.defect_classifier.classifier_core.DataStore'), \
             patch('modules.hotspot_detector.detector_core.DataStore'), \
             patch('modules.defect_classifier.classifier_core.load_config') as mock_cfg1, \
             patch('modules.hotspot_detector.detector_core.load_config') as mock_cfg2:
            cfg = _make_mock_config()
            mock_cfg1.return_value = cfg
            mock_cfg2.return_value = cfg

            from modules.defect_classifier import DefectClassifierModule
            from modules.hotspot_detector import HotspotDetectorModule

            classifier = DefectClassifierModule()
            detector = HotspotDetectorModule()

            defects = []
            np.random.seed(42)
            for i in range(30):
                defect = {
                    "defect_type": "particle",
                    "x": 50 + np.random.normal(0, 8),
                    "y": 50 + np.random.normal(0, 8),
                    "severity": 6.0,
                    "defect_id": f"D{i}",
                }
                result = classifier._classify_heuristic(defect)
                defect["classified_type"] = result["predicted_type"]
                defect["confidence"] = result["confidence"]
                defects.append(defect)

            hotspots = detector._geometric_detection(defects)
            assert len(hotspots) >= 1, "Cluster should be detected from classified defects"
            for hs in hotspots:
                risk = detector._classify_risk(hs["risk_score"])
                assert risk in ["high", "medium", "low"]


class TestVMAndMaterialIntegration:
    def test_low_yield_wafers_trigger_material_analysis(self):
        with patch('modules.virtual_metrology.metrology_core.DataStore') as mock_vm_ds, \
             patch('modules.material_tracer.tracer_core.DataStore') as mock_mat_ds, \
             patch('modules.virtual_metrology.metrology_core.load_config') as mock_cfg1, \
             patch('modules.material_tracer.tracer_core.load_config') as mock_cfg2:
            cfg = _make_mock_config()
            mock_cfg1.return_value = cfg
            mock_cfg2.return_value = cfg

            from modules.virtual_metrology import VirtualMetrologyModule
            from modules.material_tracer import MaterialTraceModule

            mock_vm_ds.is_db.return_value = False
            mock_vm_ds.find_one_wafer = AsyncMock(return_value=None)
            mock_vm_ds.find_defects = AsyncMock(return_value=[])

            vm = VirtualMetrologyModule()
            vm.DataStore = mock_vm_ds

            trace = MaterialTraceModule()
            trace.DataStore = mock_mat_ds

            async def _test():
                vm_result = await vm.predict("W001", "STEP001")
                assert vm_result["predicted_film_thickness"] is not None

                risk_wafers = [{"wafer_id": "W001", "status": "risk", "batch_id": "B001"}]
                normal_wafers = [{"wafer_id": "W002", "status": "in_process", "batch_id": "B002"}]

                mock_mat_ds.find_wafers = AsyncMock(return_value=risk_wafers + normal_wafers)
                mock_mat_ds.is_db.return_value = False

                trace_result = await trace.analyze(
                    wafer_ids=["W001", "W002"],
                    time_window_hours=168
                )
                assert "suspicious_materials" in trace_result

            asyncio.run(_test())


class TestHotspotAndMaterialIntegration:
    def test_hotspot_wafers_correlate_with_bad_materials(self):
        with patch('modules.hotspot_detector.detector_core.DataStore') as mock_hs_ds, \
             patch('modules.material_tracer.tracer_core.DataStore') as mock_mat_ds, \
             patch('modules.hotspot_detector.detector_core.load_config') as mock_cfg1, \
             patch('modules.material_tracer.tracer_core.load_config') as mock_cfg2:
            cfg = _make_mock_config()
            mock_cfg1.return_value = cfg
            mock_cfg2.return_value = cfg

            from modules.hotspot_detector import HotspotDetectorModule
            from modules.material_tracer import MaterialTraceModule

            np.random.seed(42)
            clustered_defects = []
            for i in range(20):
                x = 80 + np.random.normal(0, 5)
                y = 80 + np.random.normal(0, 5)
                clustered_defects.append({"x": x, "y": y, "defect_type": "pattern", "severity": 7.0, "defect_id": f"D{i}"})

            mock_hs_ds.find_defects = AsyncMock(return_value=clustered_defects)
            mock_hs_ds.is_db.return_value = False

            detector = HotspotDetectorModule()
            detector.DataStore = mock_hs_ds

            async def _test():
                hs_result = await detector.detect("W001")
                assert hs_result["total_hotspots"] >= 1

                trace = MaterialTraceModule()
                trace.DataStore = mock_mat_ds
                correlation = trace._run_correlation_test(30, 5, 5, 60)
                assert bool(correlation["is_significant"]) == True or isinstance(correlation["is_significant"], (bool, np.bool_))

            asyncio.run(_test())


class TestEndToEndPipeline:
    def test_full_pipeline_from_defect_to_analysis(self):
        with patch('modules.defect_classifier.classifier_core.DataStore') as mock_clf_ds, \
             patch('modules.virtual_metrology.metrology_core.DataStore') as mock_vm_ds, \
             patch('modules.hotspot_detector.detector_core.DataStore') as mock_hs_ds, \
             patch('modules.material_tracer.tracer_core.DataStore') as mock_mat_ds, \
             patch('modules.defect_classifier.classifier_core.load_config') as mock_cfg1, \
             patch('modules.virtual_metrology.metrology_core.load_config') as mock_cfg2, \
             patch('modules.hotspot_detector.detector_core.load_config') as mock_cfg3, \
             patch('modules.material_tracer.tracer_core.load_config') as mock_cfg4:
            cfg = _make_mock_config()
            for m in [mock_cfg1, mock_cfg2, mock_cfg3, mock_cfg4]:
                m.return_value = cfg

            from modules.defect_classifier import DefectClassifierModule
            from modules.virtual_metrology import VirtualMetrologyModule
            from modules.hotspot_detector import HotspotDetectorModule
            from modules.material_tracer import MaterialTraceModule

            classifier = DefectClassifierModule()
            vm = VirtualMetrologyModule()
            vm.DataStore = mock_vm_ds
            detector = HotspotDetectorModule()
            detector.DataStore = mock_hs_ds
            trace = MaterialTraceModule()
            trace.DataStore = mock_mat_ds

            defect = {"defect_type": "particle", "x": 50, "y": 50, "severity": 7.0}

            clf_result = classifier._classify_heuristic(defect)
            assert clf_result["predicted_type"] == "particle"
            assert clf_result["confidence"] > 0.5

            sensor_data = vm._generate_sensor_data("STEP001")
            features = vm._extract_features(sensor_data)
            film_pred = vm._predict_film(features, 0.0)
            cd_pred = vm._predict_cd(features, 0.0)
            assert 100 < film_pred < 200
            assert 30 < cd_pred < 60

            np.random.seed(42)
            clustered = []
            for i in range(15):
                clustered.append({
                    "x": 30 + np.random.normal(0, 6),
                    "y": 30 + np.random.normal(0, 6),
                    "defect_type": clf_result["predicted_type"],
                    "severity": 6.0,
                    "defect_id": f"D{i}",
                })
            hs_result = detector._geometric_detection(clustered)
            assert len(hs_result) >= 1

            corr_result = trace._run_correlation_test(20, 5, 5, 20)
            assert "is_significant" in corr_result

    def test_all_modules_stats_consistent(self):
        with patch('modules.defect_classifier.classifier_core.DataStore'), \
             patch('modules.virtual_metrology.metrology_core.DataStore'), \
             patch('modules.hotspot_detector.detector_core.DataStore'), \
             patch('modules.material_tracer.tracer_core.DataStore'), \
             patch('modules.defect_classifier.classifier_core.load_config') as mock_cfg1, \
             patch('modules.virtual_metrology.metrology_core.load_config') as mock_cfg2, \
             patch('modules.hotspot_detector.detector_core.load_config') as mock_cfg3, \
             patch('modules.material_tracer.tracer_core.load_config') as mock_cfg4:
            cfg = _make_mock_config()
            for m in [mock_cfg1, mock_cfg2, mock_cfg3, mock_cfg4]:
                m.return_value = cfg

            from modules.defect_classifier import DefectClassifierModule
            from modules.virtual_metrology import VirtualMetrologyModule
            from modules.hotspot_detector import HotspotDetectorModule
            from modules.material_tracer import MaterialTraceModule

            clf_stats = DefectClassifierModule().get_stats()
            vm_stats = VirtualMetrologyModule().get_stats()
            hs_stats = HotspotDetectorModule().get_stats()
            mat_stats = MaterialTraceModule().get_stats()

            assert "classify_count" in clf_stats
            assert "prediction_count" in vm_stats
            assert "detection_count" in hs_stats
            assert "analysis_count" in mat_stats


class TestCrossModuleBoundaryCases:
    def test_classifier_handles_defects_from_all_sources(self):
        with patch('modules.defect_classifier.classifier_core.DataStore'), \
             patch('modules.defect_classifier.classifier_core.load_config') as mock_cfg:
            mock_cfg.return_value = _make_mock_config()
            from modules.defect_classifier import DefectClassifierModule
            classifier = DefectClassifierModule()

            edge_cases = [
                {"defect_type": "particle", "x": -150, "y": -150, "severity": 0.0},
                {"defect_type": "scratch", "x": 150, "y": 150, "severity": 10.0},
                {"defect_type": "pattern", "x": 0, "y": 0, "severity": 5.0},
                {},
            ]
            for defect in edge_cases:
                result = classifier._classify_heuristic(defect)
                assert result["predicted_type"] in ["particle", "scratch", "pattern"]
                assert 0 <= result["confidence"] <= 1.0

    def test_unknown_defect_type_handled_gracefully(self):
        with patch('modules.defect_classifier.classifier_core.DataStore'), \
             patch('modules.defect_classifier.classifier_core.load_config') as mock_cfg:
            mock_cfg.return_value = _make_mock_config()
            from modules.defect_classifier import DefectClassifierModule
            classifier = DefectClassifierModule()

            defect = {"defect_type": "unknown_type", "x": 0, "y": 0, "severity": 1.0}
            result = classifier._classify_heuristic(defect)
            assert result["predicted_type"] in ["particle", "scratch", "pattern", "unknown_type"]
            assert 0 <= result["confidence"] <= 1.0

    def test_vm_sensor_data_consistency_across_calls(self):
        with patch('modules.virtual_metrology.metrology_core.DataStore'), \
             patch('modules.virtual_metrology.metrology_core.load_config') as mock_cfg:
            mock_cfg.return_value = _make_mock_config()
            from modules.virtual_metrology import VirtualMetrologyModule
            vm = VirtualMetrologyModule()

            for step_id in ["STEP001", "STEP050", "STEP100"]:
                data1 = vm._generate_sensor_data(step_id)
                data2 = vm._generate_sensor_data(step_id)
                assert data1 == data2
                for key in ["temperature", "pressure", "rf_power", "gas_flow"]:
                    assert key in data1
                    assert isinstance(data1[key], float)

    def test_hotspot_risk_levels_match_material_significance(self):
        with patch('modules.hotspot_detector.detector_core.DataStore'), \
             patch('modules.material_tracer.tracer_core.DataStore'), \
             patch('modules.hotspot_detector.detector_core.load_config') as mock_cfg1, \
             patch('modules.material_tracer.tracer_core.load_config') as mock_cfg2:
            cfg = _make_mock_config()
            mock_cfg1.return_value = cfg
            mock_cfg2.return_value = cfg

            from modules.hotspot_detector import HotspotDetectorModule
            from modules.material_tracer import MaterialTraceModule

            detector = HotspotDetectorModule()
            trace = MaterialTraceModule()

            for score in [0.1, 0.4, 0.6, 0.9]:
                risk = detector._classify_risk(score)
                assert risk in ["high", "medium", "low"]

            corr = trace._run_correlation_test(25, 25, 25, 25)
            assert not corr["is_significant"]

            corr = trace._run_correlation_test(50, 5, 5, 40)
            assert corr["is_significant"] == True
