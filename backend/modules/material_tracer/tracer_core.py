import logging
import uuid
import numpy as np
from datetime import datetime, timedelta
from typing import Optional
from collections import defaultdict

from services.config_loader import load_config
from services.data_store import DataStore

logger = logging.getLogger(__name__)


class MaterialTraceModule:
    def __init__(self):
        cfg = load_config().get("material_traceability", {})
        self._material_types = cfg.get("material_types", ["silicon_wafer", "photoresist", "chemicals", "gas", "slurry"])
        self._test_method = cfg.get("correlation_test", "chi_square")
        self._significance_level = cfg.get("significance_level", 0.05)
        self._fisher_max_samples = cfg.get("fisher_max_samples", 1000)
        self._analysis_count = 0
        self._inference_enabled = cfg.get("inference_enabled", True)
        self._association_confidence_threshold = cfg.get("association_confidence_threshold", 0.5)
        self._inferred_count = 0

    async def register_material(self, material_type: str, batch_id: str,
                                 supplier: Optional[str] = None,
                                 received_date: Optional[datetime] = None,
                                 expiry_date: Optional[datetime] = None,
                                 properties: Optional[dict] = None) -> dict:
        material_id = f"MAT-{uuid.uuid4().hex[:8].upper()}"

        doc = {
            "material_id": material_id,
            "material_type": material_type,
            "batch_id": batch_id,
            "supplier": supplier,
            "received_date": received_date or datetime.utcnow(),
            "expiry_date": expiry_date,
            "properties": properties or {},
            "created_at": datetime.utcnow(),
        }

        if DataStore.is_db():
            try:
                from database import db
                await db.material_batches.insert_one(doc)
            except Exception as e:
                logger.warning(f"Failed to store material batch: {e}")

        doc.pop("_id", None)
        return doc

    async def bind_material(self, wafer_id: str, material_type: str, material_batch_id: str) -> dict:
        wafer = await DataStore.find_one_wafer({"wafer_id": wafer_id})
        if not wafer:
            return {"error": "wafer not found"}

        doc = {
            "wafer_id": wafer_id,
            "material_type": material_type,
            "material_batch_id": material_batch_id,
            "batch_id": wafer.get("batch_id", ""),
            "timestamp": datetime.utcnow(),
        }

        if DataStore.is_db():
            try:
                from database import db
                await db.material_bindings.insert_one(doc)
            except Exception as e:
                logger.warning(f"Failed to store material binding: {e}")

        return doc

    async def get_wafer_materials(self, wafer_id: str) -> list:
        if DataStore.is_db():
            try:
                from database import db
                cursor = db.material_bindings.find({"wafer_id": wafer_id})
                results = await cursor.to_list(100)
                for r in results:
                    r.pop("_id", None)
                return results
            except Exception:
                pass
        return []

    def _infer_missing_supplier(self, batch_id: str, material_type: str) -> dict:
        from .inference_engine import infer_missing_supplier
        result = infer_missing_supplier(batch_id, material_type, self._material_types)
        if result.get("inferred_supplier"):
            self._inferred_count += 1
        return result

    def _compute_association_probability(self, wafer_id: str, material_batch_id: str, material_type: str) -> dict:
        from .inference_engine import compute_association_probability
        return compute_association_probability(wafer_id, material_batch_id, material_type,
                                               self._material_types, self._association_confidence_threshold)

    async def get_trace_chain(self, wafer_id: str) -> dict:
        direct_bindings = await self.get_wafer_materials(wafer_id)
        inferred_bindings = []
        probabilistic_associations = []

        bound_material_types = set()

        for binding in direct_bindings:
            bound_material_types.add(binding.get("material_type", ""))
            material_batch_id = binding.get("material_batch_id", "")
            material_info = await self._get_material_info(material_batch_id)
            supplier = material_info.get("supplier")
            if not supplier and self._inference_enabled:
                inference = self._infer_missing_supplier(
                    material_info.get("batch_id", material_batch_id),
                    binding.get("material_type", ""),
                )
                binding["inferred_supplier"] = inference["inferred_supplier"]
                binding["inference_method"] = inference["inference_method"]
                binding["inference_confidence"] = inference["confidence"]
                inferred_bindings.append(binding)

        for mtype in self._material_types:
            if mtype not in bound_material_types:
                if not DataStore.is_db():
                    continue
                try:
                    from database import db
                    cursor = db.material_batches.find({"material_type": mtype})
                    candidates = await cursor.to_list(10)
                    for candidate in candidates:
                        candidate.pop("_id", None)
                        assoc = self._compute_association_probability(
                            wafer_id,
                            candidate.get("material_id", ""),
                            mtype,
                        )
                        probabilistic_associations.append(assoc)
                except Exception:
                    pass

        total_material_types = len(self._material_types)
        types_with_bindings = len(bound_material_types)
        chain_completeness = types_with_bindings / total_material_types if total_material_types > 0 else 0.0

        has_missing = len(inferred_bindings) > 0 or len(probabilistic_associations) > 0

        return {
            "wafer_id": wafer_id,
            "direct_bindings": direct_bindings,
            "inferred_bindings": inferred_bindings,
            "probabilistic_associations": probabilistic_associations,
            "chain_completeness": round(chain_completeness, 4),
            "has_missing_data": has_missing,
        }

    async def analyze(self, wafer_ids: Optional[list] = None,
                       batch_id: Optional[str] = None,
                       time_window_hours: int = 168) -> dict:
        target_wafers = await self._get_target_wafers(wafer_ids, batch_id, time_window_hours)
        if not target_wafers:
            return {
                "suspicious_materials": [],
                "analysis_summary": {"message": "No wafers found for analysis"},
                "timestamp": datetime.utcnow(),
            }

        risk_wafer_ids = set()
        normal_wafer_ids = set()
        for w in target_wafers:
            if w.get("status") == "risk" or (w.get("predicted_yield") and w["predicted_yield"] < 90):
                risk_wafer_ids.add(w["wafer_id"])
            else:
                normal_wafer_ids.add(w["wafer_id"])

        material_bindings = await self._get_material_bindings(
            list(risk_wafer_ids | normal_wafer_ids)
        )

        material_wafer_map = defaultdict(lambda: {"risk": set(), "normal": set()})
        for binding in material_bindings:
            wid = binding.get("wafer_id", "")
            mb_id = binding.get("material_batch_id", "")
            if wid in risk_wafer_ids:
                material_wafer_map[mb_id]["risk"].add(wid)
            elif wid in normal_wafer_ids:
                material_wafer_map[mb_id]["normal"].add(wid)

        suspicious_materials = []
        for mb_id, groups in material_wafer_map.items():
            risk_count = len(groups["risk"])
            normal_count = len(groups["normal"])
            total_with_material = risk_count + normal_count

            if total_with_material < 2:
                continue

            total_risk = len(risk_wafer_ids)
            total_normal = len(normal_wafer_ids)
            total_wafers = total_risk + total_normal

            if total_wafers == 0:
                continue

            result = self._run_correlation_test(
                risk_count, normal_count,
                total_risk - risk_count, total_normal - normal_count,
            )

            if result["is_significant"]:
                material_info = await self._get_material_info(mb_id)
                suspicious_materials.append({
                    "material_type": material_info.get("material_type", "unknown"),
                    "material_batch_id": mb_id,
                    "test_method": result["test_method"],
                    "statistic": round(result["statistic"], 4),
                    "p_value": round(result["p_value"], 6),
                    "is_significant": result["is_significant"],
                    "affected_wafer_count": risk_count,
                    "total_wafers_with_material": total_with_material,
                })

        suspicious_materials.sort(key=lambda x: x["p_value"])

        inferred_count = 0
        complete_count = 0
        total_checked = len(suspicious_materials)

        for mat in suspicious_materials:
            material_info = await self._get_material_info(mat["material_batch_id"])
            supplier = material_info.get("supplier")
            if not supplier and self._inference_enabled:
                inference = self._infer_missing_supplier(
                    material_info.get("batch_id", mat["material_batch_id"]),
                    mat.get("material_type", ""),
                )
                mat["inferred_supplier"] = inference["inferred_supplier"]
                inferred_count += 1
            else:
                complete_count += 1

        chain_completeness = complete_count / total_checked if total_checked > 0 else 1.0

        analysis_summary = {
            "total_wafers_analyzed": len(target_wafers),
            "risk_wafers": len(risk_wafer_ids),
            "normal_wafers": len(normal_wafer_ids),
            "material_batches_tested": len(material_wafer_map),
            "suspicious_batches_found": len(suspicious_materials),
            "significance_level": self._significance_level,
            "test_method": self._test_method,
            "inferred_suppliers": inferred_count,
            "chain_completeness": round(chain_completeness, 4),
        }

        self._analysis_count += 1

        return {
            "suspicious_materials": suspicious_materials,
            "analysis_summary": analysis_summary,
            "timestamp": datetime.utcnow(),
        }

    def _run_correlation_test(self, a: int, b: int, c: int, d: int) -> dict:
        try:
            from scipy.stats import chi2_contingency, fisher_exact

            contingency_table = [[a, b], [c, d]]

            if min(a, b, c, d) < 5 or (a + b + c + d) <= self._fisher_max_samples:
                oddsratio, p_value = fisher_exact(contingency_table)
                return {
                    "test_method": "fisher_exact",
                    "statistic": float(oddsratio),
                    "p_value": float(p_value),
                    "is_significant": p_value < self._significance_level,
                }

            chi2, p_value, dof, expected = chi2_contingency(contingency_table, correction=True)
            return {
                "test_method": "chi_square",
                "statistic": float(chi2),
                "p_value": float(p_value),
                "is_significant": p_value < self._significance_level,
            }
        except ImportError:
            n = a + b + c + d
            if n == 0:
                return {"test_method": "heuristic", "statistic": 0.0, "p_value": 1.0, "is_significant": False}

            risk_rate = a / (a + b) if (a + b) > 0 else 0
            overall_rate = (a + c) / n if n > 0 else 0
            diff = abs(risk_rate - overall_rate)

            p_value = max(0.01, 1.0 - diff * 5)
            statistic = diff * 10

            return {
                "test_method": "heuristic",
                "statistic": round(statistic, 4),
                "p_value": round(p_value, 4),
                "is_significant": p_value < self._significance_level,
            }
        except Exception as e:
            logger.warning(f"Correlation test failed: {e}")
            return {"test_method": "error", "statistic": 0.0, "p_value": 1.0, "is_significant": False}

    async def _get_target_wafers(self, wafer_ids: Optional[list],
                                  batch_id: Optional[str],
                                  time_window_hours: int) -> list:
        query = {}
        if wafer_ids:
            query["wafer_id"] = {"$in": wafer_ids}
        elif batch_id:
            query["batch_id"] = batch_id
        else:
            since = datetime.utcnow() - timedelta(hours=time_window_hours)
            query["updated_at"] = {"$gte": since}

        return await DataStore.find_wafers(query, limit=500)

    async def _get_material_bindings(self, wafer_ids: list) -> list:
        if DataStore.is_db():
            try:
                from database import db
                cursor = db.material_bindings.find({"wafer_id": {"$in": wafer_ids}})
                return await cursor.to_list(10000)
            except Exception:
                pass
        return []

    async def _get_material_info(self, material_batch_id: str) -> dict:
        if DataStore.is_db():
            try:
                from database import db
                doc = await db.material_batches.find_one({"material_id": material_batch_id})
                if doc:
                    doc.pop("_id", None)
                    return doc
            except Exception:
                pass
        return {}

    async def generate_demo_bindings(self) -> int:
        if not DataStore.is_db():
            return 0

        try:
            from database import db

            existing = await db.material_bindings.count_documents({})
            if existing > 0:
                return 0

            materials = []
            for mtype in self._material_types:
                for i in range(3):
                    mat_id = f"MAT-{mtype[:4].upper()}-{i + 1:03d}"
                    materials.append({
                        "material_id": mat_id,
                        "material_type": mtype,
                        "batch_id": f"BLN-{mtype[:3].upper()}-{2026}-{i + 1:02d}",
                        "supplier": f"Supplier_{mtype}_{chr(65 + i)}",
                        "received_date": datetime.utcnow(),
                        "properties": {"purity": round(0.99 - i * 0.005, 3)},
                        "created_at": datetime.utcnow(),
                    })

            await db.material_batches.insert_many(materials)

            wafers = await DataStore.find_wafers(limit=200)
            bindings = []
            import random
            rng = random.Random(42)

            for wafer in wafers:
                for mtype in self._material_types:
                    idx = rng.randint(0, 2)
                    mat_id = f"MAT-{mtype[:4].upper()}-{idx + 1:03d}"
                    if wafer.get("status") == "risk" and idx == 0:
                        mat_id = f"MAT-{mtype[:4].upper()}-001"

                    bindings.append({
                        "wafer_id": wafer["wafer_id"],
                        "material_type": mtype,
                        "material_batch_id": mat_id,
                        "batch_id": wafer.get("batch_id", ""),
                        "timestamp": datetime.utcnow(),
                    })

            if bindings:
                await db.material_bindings.insert_many(bindings)

            logger.info(f"Generated {len(materials)} materials and {len(bindings)} bindings")
            return len(bindings)
        except Exception as e:
            logger.warning(f"Demo binding generation failed: {e}")
            return 0

    def get_stats(self) -> dict:
        return {
            "material_types": self._material_types,
            "test_method": self._test_method,
            "significance_level": self._significance_level,
            "analysis_count": self._analysis_count,
            "inference_enabled": self._inference_enabled,
            "inferred_count": self._inferred_count,
            "association_confidence_threshold": self._association_confidence_threshold,
        }


material_trace_module = MaterialTraceModule()
