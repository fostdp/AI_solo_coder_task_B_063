import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
from datetime import datetime
import numpy as np
import pytest

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))


class TestMissingSupplierInference:
    def setup_method(self):
        with patch('modules.material_tracer.tracer_core.DataStore'), \
             patch('modules.material_tracer.tracer_core.load_config') as mock_cfg:
            mock_cfg.return_value = {
                "material_traceability": {
                    "material_types": ["silicon_wafer", "photoresist", "chemicals", "gas", "slurry"],
                    "correlation_test": "chi_square",
                    "significance_level": 0.05,
                    "fisher_max_samples": 1000,
                    "inference_enabled": True,
                    "association_confidence_threshold": 0.5,
                }
            }
            from modules.material_tracer import MaterialTraceModule
            self.trace = MaterialTraceModule()

    def test_infer_from_bln_prefix_silicon(self):
        result = self.trace._infer_missing_supplier("BLN-SIL-2026-01", "silicon_wafer")
        assert result["inferred_supplier"] == "Silicon_Corp"
        assert result["inference_method"] == "batch_id_pattern"
        assert result["confidence"] == 0.8

    def test_infer_from_bln_prefix_photoresist(self):
        result = self.trace._infer_missing_supplier("BLN-PHO-2026-01", "photoresist")
        assert result["inferred_supplier"] == "PhotoChem_Ltd"

    def test_infer_from_bln_prefix_chemicals(self):
        result = self.trace._infer_missing_supplier("BLN-CHE-2026-01", "chemicals")
        assert result["inferred_supplier"] == "ChemSupply_Inc"

    def test_infer_from_bln_prefix_gas(self):
        result = self.trace._infer_missing_supplier("BLN-GAS-2026-01", "gas")
        assert result["inferred_supplier"] == "GasTech_Co"

    def test_infer_from_bln_prefix_slurry(self):
        result = self.trace._infer_missing_supplier("BLN-SLU-2026-01", "slurry")
        assert result["inferred_supplier"] == "SlurryPro_Ltd"

    def test_infer_unknown_prefix(self):
        result = self.trace._infer_missing_supplier("BLN-XYZ-2026-01", "unknown")
        assert "Inferred_Supplier_XYZ" == result["inferred_supplier"]
        assert result["confidence"] == 0.8

    def test_infer_from_material_type_default(self):
        result = self.trace._infer_missing_supplier("OTHER-001", "silicon_wafer")
        assert result["inferred_supplier"] == "Silicon_Corp"
        assert result["inference_method"] == "material_type_default"
        assert result["confidence"] == 0.5

    def test_infer_unknown_material_type(self):
        result = self.trace._infer_missing_supplier("OTHER-001", "exotic_material")
        assert "Inferred_Supplier_" in result["inferred_supplier"]
        assert result["confidence"] == 0.5

    def test_infer_increments_count(self):
        initial = self.trace._inferred_count
        self.trace._infer_missing_supplier("BLN-SIL-2026-01", "silicon_wafer")
        assert self.trace._inferred_count == initial + 1


class TestProbabilisticAssociation:
    def setup_method(self):
        with patch('modules.material_tracer.tracer_core.DataStore'), \
             patch('modules.material_tracer.tracer_core.load_config') as mock_cfg:
            mock_cfg.return_value = {
                "material_traceability": {
                    "material_types": ["silicon_wafer", "photoresist", "chemicals", "gas", "slurry"],
                    "correlation_test": "chi_square",
                    "significance_level": 0.05,
                    "fisher_max_samples": 1000,
                    "inference_enabled": True,
                    "association_confidence_threshold": 0.5,
                }
            }
            from modules.material_tracer import MaterialTraceModule
            self.trace = MaterialTraceModule()

    def test_association_structure(self):
        result = self.trace._compute_association_probability("W001", "MAT-SILI-001", "silicon_wafer")
        assert "wafer_id" in result
        assert "material_batch_id" in result
        assert "material_type" in result
        assert "association_probability" in result
        assert "factors" in result
        assert "link_type" in result

    def test_known_material_type_higher_probability(self):
        result = self.trace._compute_association_probability("W001", "MAT-001", "silicon_wafer")
        assert result["factors"]["material_type_consistency"] == 0.2

    def test_unknown_material_type_no_bonus(self):
        result = self.trace._compute_association_probability("W001", "MAT-001", "exotic")
        assert result["factors"]["material_type_consistency"] == 0.0

    def test_probability_between_0_and_1(self):
        for _ in range(20):
            result = self.trace._compute_association_probability("W001", "MAT-001", "silicon_wafer")
            assert 0 <= result["association_probability"] <= 1.0

    def test_link_type_based_on_threshold(self):
        result = self.trace._compute_association_probability("W001", "MAT-001", "silicon_wafer")
        assert result["link_type"] in ["probable_link", "unlikely_link"]


class TestTraceChain:
    def setup_method(self):
        with patch('modules.material_tracer.tracer_core.DataStore') as mock_ds, \
             patch('modules.material_tracer.tracer_core.load_config') as mock_cfg:
            mock_cfg.return_value = {
                "material_traceability": {
                    "material_types": ["silicon_wafer", "photoresist", "chemicals", "gas", "slurry"],
                    "correlation_test": "chi_square",
                    "significance_level": 0.05,
                    "fisher_max_samples": 1000,
                    "inference_enabled": True,
                    "association_confidence_threshold": 0.5,
                }
            }
            mock_ds.is_db.return_value = False
            from modules.material_tracer import MaterialTraceModule
            self.trace = MaterialTraceModule()
            self.trace.DataStore = mock_ds

    def test_trace_chain_no_db(self):
        async def _test():
            result = await self.trace.get_trace_chain("W001")
            assert result["wafer_id"] == "W001"
            assert result["direct_bindings"] == []
            assert "chain_completeness" in result
            assert "has_missing_data" in result
        asyncio.run(_test())

    def test_trace_chain_with_bindings(self):
        bindings = [
            {"wafer_id": "W001", "material_type": "silicon_wafer", "material_batch_id": "MAT-SILI-001"},
            {"wafer_id": "W001", "material_type": "photoresist", "material_batch_id": "MAT-PHOT-001"},
        ]
        with patch.object(self.trace, 'get_wafer_materials', new_callable=AsyncMock, return_value=bindings), \
             patch.object(self.trace, '_get_material_info', new_callable=AsyncMock, return_value={"supplier": "TestCorp", "batch_id": "BLN-SIL-2026-01"}):
            async def _test():
                result = await self.trace.get_trace_chain("W001")
                assert len(result["direct_bindings"]) == 2
                assert result["chain_completeness"] > 0
            asyncio.run(_test())

    def test_trace_chain_infers_missing_supplier(self):
        bindings = [
            {"wafer_id": "W001", "material_type": "silicon_wafer", "material_batch_id": "MAT-SILI-001"},
        ]
        with patch.object(self.trace, 'get_wafer_materials', new_callable=AsyncMock, return_value=bindings), \
             patch.object(self.trace, '_get_material_info', new_callable=AsyncMock, return_value={"batch_id": "BLN-SIL-2026-01"}):
            async def _test():
                result = await self.trace.get_trace_chain("W001")
                assert len(result["inferred_bindings"]) >= 1
                assert result["has_missing_data"] == True
            asyncio.run(_test())

    def test_chain_completeness_calculation(self):
        bindings = [
            {"wafer_id": "W001", "material_type": "silicon_wafer", "material_batch_id": "MAT-SILI-001"},
            {"wafer_id": "W001", "material_type": "photoresist", "material_batch_id": "MAT-PHOT-001"},
        ]
        with patch.object(self.trace, 'get_wafer_materials', new_callable=AsyncMock, return_value=bindings), \
             patch.object(self.trace, '_get_material_info', new_callable=AsyncMock, return_value={"supplier": "TestCorp"}):
            async def _test():
                result = await self.trace.get_trace_chain("W001")
                assert 0 <= result["chain_completeness"] <= 1.0
            asyncio.run(_test())


class TestInferenceInStats:
    def setup_method(self):
        with patch('modules.material_tracer.tracer_core.DataStore'), \
             patch('modules.material_tracer.tracer_core.load_config') as mock_cfg:
            mock_cfg.return_value = {
                "material_traceability": {
                    "material_types": ["silicon_wafer", "photoresist", "chemicals", "gas", "slurry"],
                    "correlation_test": "chi_square",
                    "significance_level": 0.05,
                    "fisher_max_samples": 1000,
                    "inference_enabled": True,
                    "association_confidence_threshold": 0.5,
                }
            }
            from modules.material_tracer import MaterialTraceModule
            self.trace = MaterialTraceModule()

    def test_stats_include_inference_fields(self):
        stats = self.trace.get_stats()
        assert "inference_enabled" in stats
        assert "inferred_count" in stats
        assert "association_confidence_threshold" in stats

    def test_inference_disabled(self):
        with patch('modules.material_tracer.tracer_core.DataStore'), \
             patch('modules.material_tracer.tracer_core.load_config') as mock_cfg:
            mock_cfg.return_value = {
                "material_traceability": {
                    "material_types": ["silicon_wafer", "photoresist", "chemicals", "gas", "slurry"],
                    "correlation_test": "chi_square",
                    "significance_level": 0.05,
                    "fisher_max_samples": 1000,
                    "inference_enabled": False,
                    "association_confidence_threshold": 0.5,
                }
            }
            from modules.material_tracer import MaterialTraceModule
            trace2 = MaterialTraceModule()
            assert trace2._inference_enabled == False
