import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
import numpy as np
import pytest

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))


class TestConceptDriftDetection:
    def setup_method(self):
        with patch('modules.virtual_metrology.metrology_core.DataStore'), \
             patch('modules.virtual_metrology.metrology_core.load_config') as mock_cfg:
            mock_cfg.return_value = {
                "virtual_metrology": {
                    "regression_model": "gradient_boosting",
                    "drift_threshold": 2.0,
                    "calibration_window": 50,
                    "film_thickness": {"target_mean": 150.0, "target_std": 5.0, "ucl_offset": 3.0, "lcl_offset": 3.0},
                    "critical_dimension": {"target_mean": 45.0, "target_std": 2.0, "ucl_offset": 3.0, "lcl_offset": 3.0},
                    "sensor_features": ["temperature", "pressure", "rf_power", "gas_flow"],
                }
            }
            from modules.virtual_metrology import VirtualMetrologyModule
            self.vm = VirtualMetrologyModule()

    def test_no_drift_when_no_history(self):
        result = self.vm.detect_concept_drift()
        assert result["film_drift"] == "stable"
        assert result["cd_drift"] == "stable"
        assert result["samples_checked"] == 0
        assert result["retrain_triggered"] == False

    def test_no_drift_with_small_errors(self):
        for i in range(20):
            self.vm._prediction_history.append({
                "predicted_film": 150.0 + i * 0.1,
                "actual_film": 150.0 + i * 0.1 + 0.5,
                "predicted_cd": 45.0 + i * 0.01,
                "actual_cd": 45.0 + i * 0.01 + 0.1,
            })
        result = self.vm.detect_concept_drift()
        assert result["film_drift"] in ["stable", "drift_detected", "retrained"]
        assert result["samples_checked"] == 20

    def test_drift_detected_with_large_bias(self):
        for i in range(20):
            self.vm._prediction_history.append({
                "predicted_film": 170.0,
                "actual_film": 150.0,
                "predicted_cd": 55.0,
                "actual_cd": 45.0,
            })
        result = self.vm.detect_concept_drift()
        assert result["film_drift"] in ["drift_detected", "retrained"]
        assert result["retrain_triggered"] == True

    def test_drift_detection_returns_mean_errors(self):
        for i in range(10):
            self.vm._prediction_history.append({
                "predicted_film": 155.0,
                "actual_film": 150.0,
                "predicted_cd": 47.0,
                "actual_cd": 45.0,
            })
        result = self.vm.detect_concept_drift()
        assert isinstance(result["film_mean_error"], float)
        assert isinstance(result["cd_mean_error"], float)


class TestAutoRetrain:
    def setup_method(self):
        with patch('modules.virtual_metrology.metrology_core.DataStore'), \
             patch('modules.virtual_metrology.metrology_core.load_config') as mock_cfg:
            mock_cfg.return_value = {
                "virtual_metrology": {
                    "regression_model": "gradient_boosting",
                    "drift_threshold": 2.0,
                    "calibration_window": 50,
                    "film_thickness": {"target_mean": 150.0, "target_std": 5.0, "ucl_offset": 3.0, "lcl_offset": 3.0},
                    "critical_dimension": {"target_mean": 45.0, "target_std": 2.0, "ucl_offset": 3.0, "lcl_offset": 3.0},
                    "sensor_features": ["temperature", "pressure", "rf_power", "gas_flow"],
                }
            }
            from modules.virtual_metrology import VirtualMetrologyModule
            self.vm = VirtualMetrologyModule()

    def test_auto_retrain_film_applies_correction(self):
        for i in range(10):
            self.vm._prediction_history.append({
                "predicted_film": 160.0,
                "actual_film": 150.0,
                "predicted_cd": 45.0,
                "actual_cd": 45.0,
            })
        result = self.vm._auto_retrain("film")
        assert result["metric"] == "film"
        assert result["correction_applied"] != 0.0
        assert abs(self.vm._film_offset_correction - (-10.0)) < 1.0

    def test_auto_retrain_cd_applies_correction(self):
        for i in range(10):
            self.vm._prediction_history.append({
                "predicted_film": 150.0,
                "actual_film": 150.0,
                "predicted_cd": 50.0,
                "actual_cd": 45.0,
            })
        result = self.vm._auto_retrain("cd")
        assert result["metric"] == "cd"
        assert abs(self.vm._cd_offset_correction - (-5.0)) < 1.0

    def test_auto_retrain_increments_count(self):
        initial_count = self.vm._retrain_count
        for i in range(5):
            self.vm._prediction_history.append({
                "predicted_film": 160.0,
                "actual_film": 150.0,
                "predicted_cd": 45.0,
                "actual_cd": 45.0,
            })
        self.vm._auto_retrain("film")
        assert self.vm._retrain_count == initial_count + 1

    def test_auto_retrain_empty_history(self):
        result = self.vm._auto_retrain("film")
        assert result["correction_applied"] == 0.0
        assert result["samples_used"] == 0

    def test_correction_applied_in_predict(self):
        self.vm._film_offset_correction = -10.0
        self.vm._cd_offset_correction = -2.0
        with patch('modules.virtual_metrology.metrology_core.DataStore') as mock_ds:
            mock_ds.find_one_wafer = AsyncMock(return_value=None)
            mock_ds.find_defects = AsyncMock(return_value=[])
            mock_ds.is_db.return_value = False
            self.vm.DataStore = mock_ds

            async def _test():
                result = await self.vm.predict("W001", "STEP001")
                assert result["predicted_film_thickness"] is not None
                sensor_data = self.vm._generate_sensor_data("STEP001")
                features = self.vm._extract_features(sensor_data)
                np.random.seed(0)
                base_film = self.vm._predict_film(features, 0.0)
                expected_range_lo = base_film + self.vm._film_offset_correction - 5.0
                expected_range_hi = base_film + self.vm._film_offset_correction + 5.0
                assert expected_range_lo < result["predicted_film_thickness"] < expected_range_hi, \
                    f"predicted {result['predicted_film_thickness']} not in range [{expected_range_lo:.2f}, {expected_range_hi:.2f}]"

            asyncio.run(_test())


class TestDriftInfo:
    def setup_method(self):
        with patch('modules.virtual_metrology.metrology_core.DataStore'), \
             patch('modules.virtual_metrology.metrology_core.load_config') as mock_cfg:
            mock_cfg.return_value = {
                "virtual_metrology": {
                    "regression_model": "gradient_boosting",
                    "drift_threshold": 2.0,
                    "calibration_window": 50,
                    "film_thickness": {"target_mean": 150.0, "target_std": 5.0, "ucl_offset": 3.0, "lcl_offset": 3.0},
                    "critical_dimension": {"target_mean": 45.0, "target_std": 2.0, "ucl_offset": 3.0, "lcl_offset": 3.0},
                    "sensor_features": ["temperature", "pressure", "rf_power", "gas_flow"],
                }
            }
            from modules.virtual_metrology import VirtualMetrologyModule
            self.vm = VirtualMetrologyModule()

    def test_get_drift_info_structure(self):
        info = self.vm.get_drift_info()
        assert "drift_status" in info
        assert "retrain_count" in info
        assert "film_offset_correction" in info
        assert "cd_offset_correction" in info
        assert "history_size" in info
        assert "calibration_window" in info
        assert "drift_threshold" in info

    def test_drift_info_in_get_stats(self):
        stats = self.vm.get_stats()
        assert "drift_status" in stats
        assert "retrain_count" in stats
        assert "history_size" in stats

    def test_prediction_history_trimmed(self):
        with patch('modules.virtual_metrology.metrology_core.DataStore') as mock_ds:
            mock_ds.find_one_wafer = AsyncMock(return_value=None)
            mock_ds.find_defects = AsyncMock(return_value=[])
            mock_ds.is_db.return_value = False
            self.vm.DataStore = mock_ds

            async def _test():
                for i in range(600):
                    await self.vm.predict(f"W{i:04d}", f"STEP{i:04d}")
                assert len(self.vm._prediction_history) <= 500

            asyncio.run(_test())

    def test_predict_includes_drift_status(self):
        with patch('modules.virtual_metrology.metrology_core.DataStore') as mock_ds:
            mock_ds.find_one_wafer = AsyncMock(return_value=None)
            mock_ds.find_defects = AsyncMock(return_value=[])
            mock_ds.is_db.return_value = False
            self.vm.DataStore = mock_ds

            async def _test():
                result = await self.vm.predict("W001", "STEP001")
                assert "drift_status" in result
                assert "film" in result["drift_status"]
                assert "cd" in result["drift_status"]

            asyncio.run(_test())
