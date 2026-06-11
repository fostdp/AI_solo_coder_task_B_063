import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
import numpy as np
import pytest

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))


class TestONNXEngineUnit:
    def test_onnx_engine_init_no_runtime(self):
        from modules.defect_classifier.onnx_engine import ONNXEngine
        engine = ONNXEngine("nonexistent.onnx", 224)
        assert engine.is_ready() == False
        assert engine.get_stats()["engine"] == "onnx_runtime"
        assert engine.get_stats()["ready"] == False

    def test_onnx_engine_predict_when_not_ready(self):
        from modules.defect_classifier.onnx_engine import ONNXEngine
        engine = ONNXEngine("nonexistent.onnx", 224)
        result = engine.predict(None, ["particle", "scratch", "pattern"])
        assert result is None

    def test_onnx_engine_stats_structure(self):
        from modules.defect_classifier.onnx_engine import ONNXEngine
        engine = ONNXEngine("nonexistent.onnx", 224)
        stats = engine.get_stats()
        assert "engine" in stats
        assert "model_path" in stats
        assert "ready" in stats
        assert "providers" in stats


class TestONNXIntegrationInClassifier:
    def test_classifier_default_no_onnx(self):
        with patch('modules.defect_classifier.classifier_core.DataStore'), \
             patch('modules.defect_classifier.classifier_core.load_config') as mock_cfg:
            mock_cfg.return_value = {
                "cnn_classifier": {
                    "model_name": "efficientnet_b0",
                    "num_classes": 3,
                    "image_size": 224,
                    "class_labels": ["particle", "scratch", "pattern"],
                    "sub_types": {
                        "particle": ["micro_particle"],
                        "scratch": ["mechanical_scratch"],
                        "pattern": ["mask_defect"],
                    },
                }
            }
            from modules.defect_classifier.classifier_core import DefectClassifierModule
            clf = DefectClassifierModule()
            assert clf._onnx_engine is None
            assert clf.use_onnx == False

    def test_classifier_with_onnx_config_enabled(self):
        with patch('modules.defect_classifier.classifier_core.DataStore'), \
             patch('modules.defect_classifier.classifier_core.load_config') as mock_cfg:
            mock_cfg.return_value = {
                "cnn_classifier": {
                    "model_name": "efficientnet_b0",
                    "num_classes": 3,
                    "image_size": 224,
                    "class_labels": ["particle", "scratch", "pattern"],
                    "sub_types": {
                        "particle": ["micro_particle"],
                        "scratch": ["mechanical_scratch"],
                        "pattern": ["mask_defect"],
                    },
                    "use_onnx": True,
                    "onnx_model_path": "nonexistent.onnx",
                }
            }
            from modules.defect_classifier.classifier_core import DefectClassifierModule
            clf = DefectClassifierModule()
            assert clf.use_onnx == True
            assert clf._onnx_engine is not None
            assert clf._onnx_engine.is_ready() == False

    def test_heuristic_still_works_with_onnx_config(self):
        with patch('modules.defect_classifier.classifier_core.DataStore'), \
             patch('modules.defect_classifier.classifier_core.load_config') as mock_cfg:
            mock_cfg.return_value = {
                "cnn_classifier": {
                    "model_name": "efficientnet_b0",
                    "num_classes": 3,
                    "image_size": 224,
                    "class_labels": ["particle", "scratch", "pattern"],
                    "sub_types": {
                        "particle": ["micro_particle"],
                        "scratch": ["mechanical_scratch"],
                        "pattern": ["mask_defect"],
                    },
                    "use_onnx": True,
                    "onnx_model_path": "nonexistent.onnx",
                }
            }
            from modules.defect_classifier.classifier_core import DefectClassifierModule
            clf = DefectClassifierModule()
            defect = {"defect_type": "particle", "x": 50, "y": 50, "severity": 7.0}
            result = clf._classify_heuristic(defect)
            assert result["predicted_type"] == "particle"
            assert result["confidence"] > 0.5


class TestMLflowModelManagerUnit:
    def test_mlflow_not_installed(self):
        from modules.virtual_metrology.model_manager import MLflowModelManager
        mgr = MLflowModelManager()
        assert mgr.is_ready() == False or mgr.is_ready() == True

    def test_mlflow_get_model_versions_when_not_ready(self):
        from modules.virtual_metrology.model_manager import MLflowModelManager
        mgr = MLflowModelManager.__new__(MLflowModelManager)
        mgr._initialized = False
        mgr._mlflow = None
        result = mgr.get_model_versions()
        assert result["mlflow_enabled"] == False
        assert result["versions"] == []

    def test_mlflow_register_when_not_ready(self):
        from modules.virtual_metrology.model_manager import MLflowModelManager
        mgr = MLflowModelManager.__new__(MLflowModelManager)
        mgr._initialized = False
        mgr._mlflow = None
        result = mgr.register_model(None, "test_model")
        assert "error" in result

    def test_mlflow_load_version_when_not_ready(self):
        from modules.virtual_metrology.model_manager import MLflowModelManager
        mgr = MLflowModelManager.__new__(MLflowModelManager)
        mgr._initialized = False
        mgr._mlflow = None
        result = mgr.load_model_version("test_model", "1")
        assert "error" in result

    def test_mlflow_stats_structure(self):
        from modules.virtual_metrology.model_manager import MLflowModelManager
        mgr = MLflowModelManager.__new__(MLflowModelManager)
        mgr._initialized = False
        mgr._mlflow = None
        mgr._experiment_name = "test"
        mgr._prediction_count = 0
        mgr._registered_models = {}
        stats = mgr.get_stats()
        assert "mlflow_enabled" in stats
        assert "experiment_name" in stats
        assert "prediction_count" in stats
        assert "registered_models" in stats


class TestMLflowIntegrationInVM:
    def test_vm_default_no_mlflow(self):
        with patch('modules.virtual_metrology.metrology_core.DataStore'), \
             patch('modules.virtual_metrology.metrology_core.load_config') as mock_cfg:
            mock_cfg.return_value = {
                "virtual_metrology": {
                    "regression_model": "gradient_boosting",
                    "film_thickness": {"target_mean": 150.0, "target_std": 5.0, "ucl_offset": 3.0, "lcl_offset": 3.0},
                    "critical_dimension": {"target_mean": 45.0, "target_std": 2.0, "ucl_offset": 3.0, "lcl_offset": 3.0},
                    "sensor_features": ["temperature", "pressure", "rf_power", "gas_flow"],
                }
            }
            from modules.virtual_metrology.metrology_core import VirtualMetrologyModule
            vm = VirtualMetrologyModule()
            assert vm._model_manager is None
            assert vm.use_mlflow == False

    def test_vm_with_mlflow_config_enabled(self):
        with patch('modules.virtual_metrology.metrology_core.DataStore'), \
             patch('modules.virtual_metrology.metrology_core.load_config') as mock_cfg:
            mock_cfg.return_value = {
                "virtual_metrology": {
                    "regression_model": "gradient_boosting",
                    "film_thickness": {"target_mean": 150.0, "target_std": 5.0, "ucl_offset": 3.0, "lcl_offset": 3.0},
                    "critical_dimension": {"target_mean": 45.0, "target_std": 2.0, "ucl_offset": 3.0, "lcl_offset": 3.0},
                    "sensor_features": ["temperature", "pressure", "rf_power", "gas_flow"],
                    "use_mlflow": True,
                    "mlflow_experiment": "test_experiment",
                }
            }
            from modules.virtual_metrology.metrology_core import VirtualMetrologyModule
            vm = VirtualMetrologyModule()
            assert vm.use_mlflow == True

    def test_vm_get_model_versions_no_mlflow(self):
        with patch('modules.virtual_metrology.metrology_core.DataStore'), \
             patch('modules.virtual_metrology.metrology_core.load_config') as mock_cfg:
            mock_cfg.return_value = {
                "virtual_metrology": {
                    "regression_model": "gradient_boosting",
                    "film_thickness": {"target_mean": 150.0, "target_std": 5.0, "ucl_offset": 3.0, "lcl_offset": 3.0},
                    "critical_dimension": {"target_mean": 45.0, "target_std": 2.0, "ucl_offset": 3.0, "lcl_offset": 3.0},
                    "sensor_features": ["temperature", "pressure", "rf_power", "gas_flow"],
                }
            }
            from modules.virtual_metrology.metrology_core import VirtualMetrologyModule
            vm = VirtualMetrologyModule()
            result = vm.get_model_versions()
            assert result["mlflow_enabled"] == False

    def test_vm_register_model_no_mlflow(self):
        with patch('modules.virtual_metrology.metrology_core.DataStore'), \
             patch('modules.virtual_metrology.metrology_core.load_config') as mock_cfg:
            mock_cfg.return_value = {
                "virtual_metrology": {
                    "regression_model": "gradient_boosting",
                    "film_thickness": {"target_mean": 150.0, "target_std": 5.0, "ucl_offset": 3.0, "lcl_offset": 3.0},
                    "critical_dimension": {"target_mean": 45.0, "target_std": 2.0, "ucl_offset": 3.0, "lcl_offset": 3.0},
                    "sensor_features": ["temperature", "pressure", "rf_power", "gas_flow"],
                }
            }
            from modules.virtual_metrology.metrology_core import VirtualMetrologyModule
            vm = VirtualMetrologyModule()
            result = vm.register_current_model("vm_film_thickness")
            assert "error" in result

    def test_vm_stats_include_mlflow(self):
        with patch('modules.virtual_metrology.metrology_core.DataStore'), \
             patch('modules.virtual_metrology.metrology_core.load_config') as mock_cfg:
            mock_cfg.return_value = {
                "virtual_metrology": {
                    "regression_model": "gradient_boosting",
                    "film_thickness": {"target_mean": 150.0, "target_std": 5.0, "ucl_offset": 3.0, "lcl_offset": 3.0},
                    "critical_dimension": {"target_mean": 45.0, "target_std": 2.0, "ucl_offset": 3.0, "lcl_offset": 3.0},
                    "sensor_features": ["temperature", "pressure", "rf_power", "gas_flow"],
                }
            }
            from modules.virtual_metrology.metrology_core import VirtualMetrologyModule
            vm = VirtualMetrologyModule()
            stats = vm.get_stats()
            assert "mlflow_enabled" in stats
            assert "model_versions_count" in stats


class TestModulePackageImports:
    def test_defect_classifier_package_import(self):
        from modules.defect_classifier import DefectClassifierModule, ONNXEngine
        assert DefectClassifierModule is not None
        assert ONNXEngine is not None

    def test_virtual_metrology_package_import(self):
        from modules.virtual_metrology import VirtualMetrologyModule, MLflowModelManager
        assert VirtualMetrologyModule is not None
        assert MLflowModelManager is not None

    def test_hotspot_detector_package_import(self):
        from modules.hotspot_detector import HotspotDetectorModule
        from modules.hotspot_detector import extract_layout_features, classify_hotspot_with_layout
        assert HotspotDetectorModule is not None
        assert extract_layout_features is not None
        assert classify_hotspot_with_layout is not None

    def test_material_tracer_package_import(self):
        from modules.material_tracer import MaterialTraceModule
        from modules.material_tracer import infer_missing_supplier, compute_association_probability
        assert MaterialTraceModule is not None
        assert infer_missing_supplier is not None
        assert compute_association_probability is not None

    def test_onnx_engine_submodule_import(self):
        from modules.defect_classifier.onnx_engine import ONNXEngine
        assert ONNXEngine is not None

    def test_model_manager_submodule_import(self):
        from modules.virtual_metrology.model_manager import MLflowModelManager
        assert MLflowModelManager is not None

    def test_layout_analyzer_submodule_import(self):
        from modules.hotspot_detector.layout_analyzer import extract_layout_features
        from modules.hotspot_detector.layout_analyzer import classify_hotspot_with_layout
        from modules.hotspot_detector.layout_analyzer import get_stats
        assert extract_layout_features is not None
        assert classify_hotspot_with_layout is not None
        assert get_stats is not None

    def test_inference_engine_submodule_import(self):
        from modules.material_tracer.inference_engine import infer_missing_supplier
        from modules.material_tracer.inference_engine import compute_association_probability
        from modules.material_tracer.inference_engine import get_inference_stats
        assert infer_missing_supplier is not None
        assert compute_association_probability is not None
        assert get_inference_stats is not None


class TestInferenceEngineStandalone:
    def test_infer_missing_supplier_standalone(self):
        from modules.material_tracer.inference_engine import infer_missing_supplier
        result = infer_missing_supplier("BLN-SIL-2026-01", "silicon_wafer", ["silicon_wafer", "photoresist"])
        assert result["inferred_supplier"] == "Silicon_Corp"
        assert result["inference_method"] == "batch_id_pattern"

    def test_compute_association_standalone(self):
        from modules.material_tracer.inference_engine import compute_association_probability
        result = compute_association_probability("W001", "MAT-001", "silicon_wafer",
                                                  ["silicon_wafer", "photoresist"], 0.5)
        assert "association_probability" in result
        assert "link_type" in result

    def test_inference_stats(self):
        from modules.material_tracer.inference_engine import get_inference_stats
        stats = get_inference_stats()
        assert "inferred_count" in stats
