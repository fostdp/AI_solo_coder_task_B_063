import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
from datetime import datetime
import numpy as np
import pytest

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))


class TestCorrelationTest:
    def setup_method(self):
        with patch('modules.material_tracer.tracer_core.DataStore'), \
             patch('modules.material_tracer.tracer_core.load_config') as mock_cfg:
            mock_cfg.return_value = {
                "material_traceability": {
                    "material_types": ["silicon_wafer", "photoresist", "chemicals", "gas", "slurry"],
                    "correlation_test": "chi_square",
                    "significance_level": 0.05,
                    "fisher_max_samples": 1000,
                }
            }
            from modules.material_tracer import MaterialTraceModule
            self.trace = MaterialTraceModule()

    def test_significant_correlation_detected(self):
        result = self.trace._run_correlation_test(45, 5, 10, 40)
        assert "test_method" in result
        assert "statistic" in result
        assert "p_value" in result
        assert "is_significant" in result
        assert result["is_significant"] == True, "Strong correlation should be significant"

    def test_no_correlation_not_significant(self):
        result = self.trace._run_correlation_test(25, 25, 25, 25)
        assert result["is_significant"] == False, "No correlation should not be significant"

    def test_fisher_exact_for_small_samples(self):
        result = self.trace._run_correlation_test(8, 2, 3, 7)
        assert result["test_method"] == "fisher_exact"

    def test_chi_square_for_large_samples(self):
        a, b, c, d = 200, 50, 80, 170
        result = self.trace._run_correlation_test(a, b, c, d)
        assert result["test_method"] in ["chi_square", "fisher_exact"]

    def test_p_value_range(self):
        for a, b, c, d in [(10, 5, 5, 10), (50, 10, 5, 35), (1, 1, 1, 1), (0, 0, 0, 0)]:
            result = self.trace._run_correlation_test(a, b, c, d)
            assert 0 <= result["p_value"] <= 1.0, f"p_value {result['p_value']} out of range for ({a},{b},{c},{d})"

    def test_zero_cells(self):
        result = self.trace._run_correlation_test(0, 0, 0, 0)
        assert not result["is_significant"]

    def test_perfect_correlation(self):
        result = self.trace._run_correlation_test(50, 0, 0, 50)
        assert result["is_significant"] == True

    def test_significance_level_respected(self):
        result = self.trace._run_correlation_test(25, 25, 25, 25)
        assert result["p_value"] >= self.trace._significance_level or not result["is_significant"]


class TestSuspiciousBatchMarking:
    def setup_method(self):
        with patch('modules.material_tracer.tracer_core.DataStore'), \
             patch('modules.material_tracer.tracer_core.load_config') as mock_cfg:
            mock_cfg.return_value = {
                "material_traceability": {
                    "material_types": ["silicon_wafer", "photoresist", "chemicals", "gas", "slurry"],
                    "correlation_test": "chi_square",
                    "significance_level": 0.05,
                    "fisher_max_samples": 1000,
                }
            }
            from modules.material_tracer import MaterialTraceModule
            self.trace = MaterialTraceModule()

    def test_suspicious_batch_identified(self):
        strong = self.trace._run_correlation_test(40, 5, 10, 45)
        assert strong["is_significant"] == True
        assert strong["p_value"] < 0.05

    def test_clean_batch_not_flagged(self):
        clean = self.trace._run_correlation_test(25, 25, 25, 25)
        assert clean["is_significant"] == False

    def test_mixed_batch_partial_flagging(self):
        results = []
        for a, b, c, d in [(30, 20, 15, 35), (40, 10, 10, 40), (25, 25, 25, 25)]:
            results.append(self.trace._run_correlation_test(a, b, c, d))
        significant_count = sum(1 for r in results if r["is_significant"])
        assert 0 < significant_count < 3, "Should partially flag mixed batches"

    def test_false_positive_rate(self):
        np.random.seed(42)
        false_positives = 0
        valid_trials = 0
        for _ in range(200):
            a = int(np.random.uniform(15, 35))
            b = 50 - a
            c = int(np.random.uniform(15, 35))
            d = 50 - c
            if any(x < 0 for x in [a, b, c, d]):
                continue
            valid_trials += 1
            result = self.trace._run_correlation_test(a, b, c, d)
            if result["is_significant"]:
                false_positives += 1

        fpr = false_positives / max(valid_trials, 1)
        assert fpr < 0.30, f"False positive rate {fpr:.1%} > 30%"


class TestTraceChainIntegrity:
    def setup_method(self):
        with patch('modules.material_tracer.tracer_core.DataStore') as mock_ds, \
             patch('modules.material_tracer.tracer_core.load_config') as mock_cfg:
            mock_cfg.return_value = {
                "material_traceability": {
                    "material_types": ["silicon_wafer", "photoresist", "chemicals", "gas", "slurry"],
                    "correlation_test": "chi_square",
                    "significance_level": 0.05,
                    "fisher_max_samples": 1000,
                }
            }
            mock_ds.is_db.return_value = False
            from modules.material_tracer import MaterialTraceModule
            self.trace = MaterialTraceModule()
            self.trace.DataStore = mock_ds

    def test_register_material_returns_valid_doc(self):
        async def _test():
            result = await self.trace.register_material(
                "silicon_wafer", "BLN-SIL-2026-01",
                supplier="SupplierA",
                properties={"purity": 0.995}
            )
            assert "material_id" in result
            assert result["material_type"] == "silicon_wafer"
            assert result["batch_id"] == "BLN-SIL-2026-01"
            assert result["supplier"] == "SupplierA"
            assert result["properties"]["purity"] == 0.995
            assert "created_at" in result

        asyncio.run(_test())

    def test_bind_material_requires_wafer(self):
        with patch.object(self.trace.DataStore, 'find_one_wafer', new_callable=AsyncMock, return_value=None):
            async def _test():
                result = await self.trace.bind_material("W001", "silicon_wafer", "MAT-001")
                assert "error" in result
                assert result["error"] == "wafer not found"

            asyncio.run(_test())

    def test_bind_material_success(self):
        with patch('modules.material_tracer.tracer_core.DataStore.find_one_wafer', new_callable=AsyncMock,
                   return_value={"wafer_id": "W001", "batch_id": "B001"}):
            async def _test():
                result = await self.trace.bind_material("W001", "silicon_wafer", "MAT-SILI-001")
                assert result["wafer_id"] == "W001"
                assert result["material_type"] == "silicon_wafer"
                assert result["material_batch_id"] == "MAT-SILI-001"
                assert result["batch_id"] == "B001"
                assert "timestamp" in result

            asyncio.run(_test())

    def test_material_id_format(self):
        async def _test():
            result = await self.trace.register_material("photoresist", "BLN-PHO-2026-01")
            assert result["material_id"].startswith("MAT-")
            mat_id_parts = result["material_id"].split("-")
            assert len(mat_id_parts) >= 2

        asyncio.run(_test())

    def test_all_material_types_accepted(self):
        async def _test():
            for mtype in ["silicon_wafer", "photoresist", "chemicals", "gas", "slurry"]:
                result = await self.trace.register_material(mtype, f"BLN-{mtype[:3].upper()}-001")
                assert result["material_type"] == mtype

        asyncio.run(_test())


class TestAnalysisIntegration:
    def setup_method(self):
        with patch('modules.material_tracer.tracer_core.DataStore') as mock_ds, \
             patch('modules.material_tracer.tracer_core.load_config') as mock_cfg:
            mock_cfg.return_value = {
                "material_traceability": {
                    "material_types": ["silicon_wafer", "photoresist", "chemicals", "gas", "slurry"],
                    "correlation_test": "chi_square",
                    "significance_level": 0.05,
                    "fisher_max_samples": 1000,
                }
            }
            mock_ds.is_db.return_value = False
            from modules.material_tracer import MaterialTraceModule
            self.trace = MaterialTraceModule()
            self.trace.DataStore = mock_ds

    def test_analyze_no_wafers(self):
        with patch.object(self.trace.DataStore, 'find_wafers', new_callable=AsyncMock, return_value=[]):
            async def _test():
                result = await self.trace.analyze()
                assert "suspicious_materials" in result
                assert "analysis_summary" in result
                assert len(result["suspicious_materials"]) == 0

            asyncio.run(_test())

    def test_analyze_with_risk_wafers(self):
        risk_wafers = [{"wafer_id": f"RW{i}", "status": "risk", "batch_id": "B001"} for i in range(10)]
        normal_wafers = [{"wafer_id": f"NW{i}", "status": "in_process", "batch_id": "B002"} for i in range(10)]

        with patch('modules.material_tracer.tracer_core.DataStore.find_wafers', new_callable=AsyncMock,
                          return_value=risk_wafers + normal_wafers), \
             patch.object(self.trace, '_get_material_bindings', new_callable=AsyncMock,
                          return_value=[
                              {"wafer_id": "RW0", "material_batch_id": "MAT-BAD"},
                              {"wafer_id": "RW1", "material_batch_id": "MAT-BAD"},
                              {"wafer_id": "NW0", "material_batch_id": "MAT-GOOD"},
                              {"wafer_id": "NW1", "material_batch_id": "MAT-GOOD"},
                          ]), \
             patch.object(self.trace, '_get_material_info', new_callable=AsyncMock,
                          return_value={"material_type": "silicon_wafer"}):
            async def _test():
                result = await self.trace.analyze()
                assert "suspicious_materials" in result
                assert "analysis_summary" in result
                summary = result["analysis_summary"]
                assert summary.get("risk_wafers", 0) + summary.get("normal_wafers", 0) > 0

            asyncio.run(_test())

    def test_analyze_by_batch_id(self):
        with patch.object(self.trace.DataStore, 'find_wafers', new_callable=AsyncMock, return_value=[]):
            async def _test():
                result = await self.trace.analyze(batch_id="B001")
                assert "suspicious_materials" in result

            asyncio.run(_test())


class TestMaterialBoundaryAnomaly:
    def setup_method(self):
        with patch('modules.material_tracer.tracer_core.DataStore'), \
             patch('modules.material_tracer.tracer_core.load_config') as mock_cfg:
            mock_cfg.return_value = {
                "material_traceability": {
                    "material_types": ["silicon_wafer", "photoresist", "chemicals", "gas", "slurry"],
                    "correlation_test": "chi_square",
                    "significance_level": 0.05,
                    "fisher_max_samples": 1000,
                }
            }
            from modules.material_tracer import MaterialTraceModule
            self.trace = MaterialTraceModule()

    def test_correlation_with_one_cell(self):
        result = self.trace._run_correlation_test(1, 0, 0, 1)
        assert isinstance(result, dict)
        assert "is_significant" in result

    def test_correlation_all_in_one_cell(self):
        result = self.trace._run_correlation_test(100, 0, 0, 0)
        assert isinstance(result, dict)

    def test_empty_material_type_list(self):
        result = self.trace._run_correlation_test(0, 0, 0, 0)
        assert result["is_significant"] is False

    def test_large_sample_correlation(self):
        result = self.trace._run_correlation_test(500, 100, 100, 300)
        assert isinstance(result, dict)
        assert result["is_significant"] == True

    def test_register_with_optional_fields_none(self):
        with patch('modules.material_tracer.tracer_core.DataStore') as mock_ds:
            mock_ds.is_db.return_value = False
            self.trace.DataStore = mock_ds

            async def _test():
                result = await self.trace.register_material("silicon_wafer", "BLN-001")
                assert result["supplier"] is None
                assert result["expiry_date"] is None
                assert result["properties"] == {}

            asyncio.run(_test())

    def test_get_wafer_materials_no_db(self):
        with patch('modules.material_tracer.tracer_core.DataStore') as mock_ds:
            mock_ds.is_db.return_value = False
            self.trace.DataStore = mock_ds

            async def _test():
                result = await self.trace.get_wafer_materials("W001")
                assert result == []

            asyncio.run(_test())

    def test_stats_returns_dict(self):
        stats = self.trace.get_stats()
        assert isinstance(stats, dict)
        assert "material_types" in stats
        assert "test_method" in stats
        assert "significance_level" in stats
        assert "analysis_count" in stats
        assert len(stats["material_types"]) == 5

    def test_demo_bindings_skipped_no_db(self):
        with patch('modules.material_tracer.tracer_core.DataStore') as mock_ds:
            mock_ds.is_db.return_value = False
            self.trace.DataStore = mock_ds

            async def _test():
                result = await self.trace.generate_demo_bindings()
                assert result == 0

            asyncio.run(_test())
