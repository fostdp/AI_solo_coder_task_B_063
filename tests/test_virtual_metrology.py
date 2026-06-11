import asyncio
import time
from unittest.mock import AsyncMock, MagicMock, patch
import numpy as np
import pytest

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))


class TestVMPredictionAccuracy:
    def setup_method(self):
        with patch('modules.virtual_metrology.metrology_core.DataStore'), \
             patch('modules.virtual_metrology.metrology_core.load_config') as mock_cfg:
            mock_cfg.return_value = {
                "virtual_metrology": {
                    "regression_model": "gradient_boosting",
                    "film_thickness": {
                        "target_mean": 150.0,
                        "target_std": 5.0,
                        "ucl_offset": 3.0,
                        "lcl_offset": 3.0,
                    },
                    "critical_dimension": {
                        "target_mean": 45.0,
                        "target_std": 2.0,
                        "ucl_offset": 3.0,
                        "lcl_offset": 3.0,
                    },
                    "sensor_features": ["temperature", "pressure", "rf_power", "gas_flow"],
                }
            }
            from modules.virtual_metrology import VirtualMetrologyModule
            self.vm = VirtualMetrologyModule()

    def test_film_prediction_range(self):
        for step_id in ["STEP001", "STEP002", "STEP003", "STEP010", "STEP050"]:
            sensor_data = self.vm._generate_sensor_data(step_id)
            features = self.vm._extract_features(sensor_data)
            prediction = self.vm._predict_film(features, 0.0)
            assert 100 < prediction < 200, f"Film prediction {prediction} out of range for {step_id}"

    def test_cd_prediction_range(self):
        for step_id in ["STEP001", "STEP002", "STEP003", "STEP010", "STEP050"]:
            sensor_data = self.vm._generate_sensor_data(step_id)
            features = self.vm._extract_features(sensor_data)
            prediction = self.vm._predict_cd(features, 0.0)
            assert 30 < prediction < 60, f"CD prediction {prediction} out of range for {step_id}"

    def test_film_r_squared_heuristic(self):
        np.random.seed(42)
        predicted_values = []
        sensor_offsets = np.array([0.02, -5.0, -0.005, -0.01])

        for i in range(200):
            sensor_data = {
                "temperature": 250.0 + np.random.normal(0, 5.0),
                "pressure": 2.5 + np.random.normal(0, 0.15),
                "rf_power": 300.0 + np.random.normal(0, 10.0),
                "gas_flow": 100.0 + np.random.normal(0, 3.0),
            }
            features = self.vm._extract_features(sensor_data)
            predicted = self.vm._predict_film(features, 0.0)
            predicted_values.append(predicted)

        predicted_arr = np.array(predicted_values)
        mean_pred = np.mean(predicted_arr)
        std_pred = np.std(predicted_arr)
        assert abs(mean_pred - 150.0) < 10, f"Mean prediction {mean_pred:.2f} too far from target 150"
        assert std_pred < 15, f"Std of predictions {std_pred:.2f} too high"

    def test_cd_r_squared_heuristic(self):
        np.random.seed(42)
        predicted_values = []
        sensor_offsets = np.array([0.005, -1.0, -0.002, -0.005])

        for i in range(200):
            sensor_data = {
                "temperature": 250.0 + np.random.normal(0, 5.0),
                "pressure": 2.5 + np.random.normal(0, 0.15),
                "rf_power": 300.0 + np.random.normal(0, 10.0),
                "gas_flow": 100.0 + np.random.normal(0, 3.0),
            }
            features = self.vm._extract_features(sensor_data)
            predicted = self.vm._predict_cd(features, 0.0)
            predicted_values.append(predicted)

        predicted_arr = np.array(predicted_values)
        mean_pred = np.mean(predicted_arr)
        std_pred = np.std(predicted_arr)
        assert abs(mean_pred - 45.0) < 5, f"Mean prediction {mean_pred:.2f} too far from target 45"
        assert std_pred < 5, f"Std of predictions {std_pred:.2f} too high"


class TestPredictionDeviation:
    def setup_method(self):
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
            from modules.virtual_metrology import VirtualMetrologyModule
            self.vm = VirtualMetrologyModule()

    def test_film_deviation_distribution(self):
        np.random.seed(42)
        deviations = []
        for i in range(500):
            sensor_data = self.vm._generate_sensor_data(f"STEP{i:03d}")
            features = self.vm._extract_features(sensor_data)
            predicted = self.vm._predict_film(features, 0.0)
            deviation = predicted - 150.0
            deviations.append(deviation)

        dev_arr = np.array(deviations)
        mean_dev = np.mean(dev_arr)
        std_dev = np.std(dev_arr)
        assert abs(mean_dev) < 15, f"Mean deviation {mean_dev:.2f} too large"
        assert std_dev < 15, f"Std deviation {std_dev:.2f} too large"

    def test_cd_deviation_distribution(self):
        np.random.seed(42)
        deviations = []
        for i in range(500):
            sensor_data = self.vm._generate_sensor_data(f"STEP{i:03d}")
            features = self.vm._extract_features(sensor_data)
            predicted = self.vm._predict_cd(features, 0.0)
            deviation = predicted - 45.0
            deviations.append(deviation)

        dev_arr = np.array(deviations)
        mean_dev = np.mean(dev_arr)
        std_dev = np.std(dev_arr)
        assert abs(mean_dev) < 5, f"Mean deviation {mean_dev:.2f} too large"
        assert std_dev < 5, f"Std deviation {std_dev:.2f} too large"

    def test_defect_factor_reduces_prediction(self):
        sensor_data = self.vm._generate_sensor_data("STEP001")
        features = self.vm._extract_features(sensor_data)
        preds_no = []
        preds_with = []
        for _ in range(50):
            preds_no.append(self.vm._predict_film(features, 0.0))
            preds_with.append(self.vm._predict_film(features, 3.0))
        avg_no = np.mean(preds_no)
        avg_with = np.mean(preds_with)
        assert avg_with < avg_no, f"Avg with defect {avg_with:.2f} should be < avg without {avg_no:.2f}"

    def test_defect_factor_caps_at_5(self):
        sensor_data = self.vm._generate_sensor_data("STEP001")
        features = self.vm._extract_features(sensor_data)
        pred_low = self.vm._predict_film(features, 5.0)
        pred_high = self.vm._predict_film(features, 50.0)
        assert pred_high <= pred_low, "High defect factor should not increase prediction"


class TestSPCControlChart:
    def setup_method(self):
        with patch('modules.virtual_metrology.metrology_core.DataStore') as mock_ds, \
             patch('modules.virtual_metrology.metrology_core.load_config') as mock_cfg:
            mock_cfg.return_value = {
                "virtual_metrology": {
                    "regression_model": "gradient_boosting",
                    "film_thickness": {"target_mean": 150.0, "target_std": 5.0, "ucl_offset": 3.0, "lcl_offset": 3.0},
                    "critical_dimension": {"target_mean": 45.0, "target_std": 2.0, "ucl_offset": 3.0, "lcl_offset": 3.0},
                    "sensor_features": ["temperature", "pressure", "rf_power", "gas_flow"],
                }
            }
            mock_ds.is_db.return_value = False
            from modules.virtual_metrology import VirtualMetrologyModule
            self.vm = VirtualMetrologyModule()
            self.vm.DataStore = mock_ds

    def test_spc_chart_structure(self):
        async def _test():
            result = await self.vm.get_spc_chart("STEP001", "film_thickness", 72)
            assert "step_id" in result
            assert "metric" in result
            assert "data_points" in result
            assert "ucl" in result
            assert "lcl" in result
            assert "cl" in result
            assert result["ucl"] > result["cl"] > result["lcl"]
            assert len(result["data_points"]) > 0

        asyncio.run(_test())

    def test_spc_film_control_limits(self):
        async def _test():
            result = await self.vm.get_spc_chart("STEP001", "film_thickness", 72)
            assert result["cl"] == 150.0
            assert result["ucl"] == 150.0 + 3.0 * 5.0
            assert result["lcl"] == 150.0 - 3.0 * 5.0

        asyncio.run(_test())

    def test_spc_cd_control_limits(self):
        async def _test():
            result = await self.vm.get_spc_chart("STEP001", "critical_dimension", 72)
            assert result["cl"] == 45.0
            assert result["ucl"] == 45.0 + 3.0 * 2.0
            assert result["lcl"] == 45.0 - 3.0 * 2.0

        asyncio.run(_test())

    def test_spc_data_points_contain_predicted_and_actual(self):
        async def _test():
            result = await self.vm.get_spc_chart("STEP001", "film_thickness", 72)
            predicted = [dp for dp in result["data_points"] if dp["is_predicted"]]
            actual = [dp for dp in result["data_points"] if not dp["is_predicted"]]
            assert len(predicted) > 0, "Should have predicted data points"
            assert len(actual) > 0, "Should have actual data points (even in synthetic mode)"

        asyncio.run(_test())

    def test_reduced_measurement_frequency_control(self):
        async def _test():
            result = await self.vm.get_spc_chart("STEP001", "film_thickness", 72)
            for dp in result["data_points"]:
                assert "value" in dp
                assert "is_predicted" in dp
                assert "ucl" in dp
                assert "lcl" in dp

            all_values = [dp["value"] for dp in result["data_points"]]
            in_control = sum(1 for v in all_values if result["lcl"] <= v <= result["ucl"])
            control_rate = in_control / len(all_values) if all_values else 0

            assert control_rate >= 0.90, f"Only {control_rate:.1%} points in control"

        asyncio.run(_test())


class TestVMBoundaryAnomaly:
    def setup_method(self):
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
            from modules.virtual_metrology import VirtualMetrologyModule
            self.vm = VirtualMetrologyModule()

    def test_sensor_data_deterministic(self):
        data1 = self.vm._generate_sensor_data("STEP001")
        data2 = self.vm._generate_sensor_data("STEP001")
        assert data1 == data2, "Same step_id should produce same sensor data"

    def test_sensor_data_different_steps(self):
        data1 = self.vm._generate_sensor_data("STEP001")
        data2 = self.vm._generate_sensor_data("STEP002")
        assert data1 != data2, "Different step_ids should produce different sensor data"

    def test_feature_extraction_order(self):
        sensor_data = {"temperature": 250.0, "pressure": 2.5, "rf_power": 300.0, "gas_flow": 100.0}
        features = self.vm._extract_features(sensor_data)
        assert features.shape == (1, 4)
        assert features[0][0] == 250.0
        assert features[0][1] == 2.5
        assert features[0][2] == 300.0
        assert features[0][3] == 100.0

    def test_missing_sensor_feature_defaults_zero(self):
        sensor_data = {"temperature": 250.0}
        features = self.vm._extract_features(sensor_data)
        assert features.shape == (1, 4)
        assert features[0][0] == 250.0
        assert features[0][1] == 0.0

    def test_zero_defect_factor(self):
        sensor_data = self.vm._generate_sensor_data("STEP001")
        features = self.vm._extract_features(sensor_data)
        pred = self.vm._predict_film(features, 0.0)
        assert pred > 0

    def test_negative_features_produce_valid_output(self):
        features = np.array([[-10.0, -0.1, -100.0, -50.0]])
        pred_film = self.vm._predict_film(features, 0.0)
        pred_cd = self.vm._predict_cd(features, 0.0)
        assert pred_film >= 0
        assert pred_cd >= 0

    def test_predict_async_missing_wafer(self):
        with patch('modules.virtual_metrology.metrology_core.DataStore') as mock_ds:
            mock_ds.find_one_wafer = AsyncMock(return_value=None)
            mock_ds.find_defects = AsyncMock(return_value=[])
            mock_ds.is_db.return_value = False
            self.vm.DataStore = mock_ds

            async def _test():
                result = await self.vm.predict("WAFER_XXX", "STEP001")
                assert "wafer_id" in result
                assert result["wafer_id"] == "WAFER_XXX"
                assert result["predicted_film_thickness"] is not None

            asyncio.run(_test())

    def test_stats_returns_dict(self):
        stats = self.vm.get_stats()
        assert isinstance(stats, dict)
        assert "model_type" in stats
        assert "film_model_loaded" in stats
        assert "cd_model_loaded" in stats
        assert "prediction_count" in stats
