import logging
import uuid
import numpy as np
from datetime import datetime
from typing import Optional
from collections import defaultdict

from services.config_loader import load_config
from services.data_store import DataStore

logger = logging.getLogger(__name__)


class HotspotDetectorModule:
    def __init__(self):
        cfg = load_config().get("hotspot_detector", {})
        self._model_type = cfg.get("model_type", "geometric_ml_hybrid")
        self._geometric_cfg = cfg.get("geometric", {})
        self._ml_cfg = cfg.get("ml", {})
        self._risk_levels = cfg.get("risk_levels", {"high": 0.8, "medium": 0.5, "low": 0.0})

        self._min_feature_spacing = self._geometric_cfg.get("min_feature_spacing", 5.0)
        self._dense_area_threshold = self._geometric_cfg.get("dense_area_threshold", 0.6)
        self._edge_proximity_threshold = self._geometric_cfg.get("edge_proximity_threshold", 20.0)
        self._feature_radius = self._ml_cfg.get("feature_radius", 30.0)
        self._confidence_threshold = self._ml_cfg.get("confidence_threshold", 0.7)

        self._ml_model = None
        self._detection_count = 0

        self._layout_cfg = cfg.get("layout", {})
        self._layout_enabled = self._layout_cfg.get("enabled", True)
        self._min_pattern_density = self._layout_cfg.get("min_pattern_density", 0.3)
        self._max_feature_spacing_layout = self._layout_cfg.get("max_feature_spacing", 15.0)
        self._layout_classifier = None
        self._false_positive_reduction_count = 0

        self._load_ml_model()

    def _load_ml_model(self):
        try:
            import os
            import pickle
            model_path = self._ml_cfg.get("model_path", "hotspot_model.pkl")
            if os.path.exists(model_path):
                with open(model_path, "rb") as f:
                    self._ml_model = pickle.load(f)
                logger.info(f"Hotspot ML model loaded from {model_path}")
            else:
                logger.info("No trained hotspot ML model found, using geometric detection")
        except Exception as e:
            logger.warning(f"Hotspot model load failed: {e}")

    async def detect(self, wafer_id: str, design_layout_id: Optional[str] = None) -> dict:
        from .layout_analyzer import extract_layout_features, classify_hotspot_with_layout

        defects = await DataStore.find_defects({"wafer_id": wafer_id}, limit=10000)

        geometric_hotspots = self._geometric_detection(defects)

        ml_hotspots = self._ml_detection(defects)

        all_hotspots = self._merge_hotspots(geometric_hotspots, ml_hotspots)

        for i, hs in enumerate(all_hotspots):
            if self._layout_enabled:
                layout_features = extract_layout_features(hs, defects, self._min_pattern_density, self._max_feature_spacing_layout)
                updated_hs = classify_hotspot_with_layout(hs, layout_features, self._min_pattern_density, self._max_feature_spacing_layout)
                all_hotspots[i] = updated_hs
                score_for_risk = updated_hs.get("adjusted_risk_score", hs.get("risk_score", 0))
            else:
                score_for_risk = hs.get("risk_score", 0)
            hs = all_hotspots[i]
            hs["risk_level"] = self._classify_risk(score_for_risk)
            if "layout_classification" not in hs:
                hs["layout_classification"] = None
                hs["layout_features"] = None

        model_used = "geometric_ml_hybrid" if self._ml_model else "geometric"

        result = {
            "wafer_id": wafer_id,
            "hotspot_regions": all_hotspots,
            "total_hotspots": len(all_hotspots),
            "high_risk_count": sum(1 for h in all_hotspots if h["risk_level"] == "high"),
            "model_used": model_used,
            "timestamp": datetime.utcnow(),
        }

        if DataStore.is_db():
            try:
                from database import db
                doc = dict(result)
                doc["timestamp"] = datetime.utcnow()
                await db.hotspot_detections.insert_one(doc)
            except Exception as e:
                logger.warning(f"Failed to store hotspot detection: {e}")

        self._detection_count += 1
        return result

    def _geometric_detection(self, defects: list) -> list:
        if not defects:
            return []

        hotspots = []
        coords = np.array([[d.get("x", 0), d.get("y", 0)] for d in defects])

        try:
            from sklearn.cluster import DBSCAN
            clustering = DBSCAN(eps=self._feature_radius, min_samples=3).fit(coords)
            labels = clustering.labels_

            unique_labels = set(labels) - {-1}
            for label in unique_labels:
                cluster_points = coords[labels == label]
                center = np.mean(cluster_points, axis=0)
                distances = np.sqrt(np.sum((cluster_points - center) ** 2, axis=1))
                radius = float(np.max(distances)) + 5.0

                density = len(cluster_points) / (np.pi * radius ** 2 + 1e-6)
                area = np.pi * (150.0 ** 2)
                global_density = len(defects) / area
                risk_score = min(density / max(global_density, 1e-6) * 0.5, 1.0)

                cluster_defects = [defects[i] for i in range(len(defects)) if labels[i] == label]
                from collections import Counter
                type_counts = Counter(d.get("defect_type", "particle") for d in cluster_defects)
                dominant_type = type_counts.most_common(1)[0][0] if type_counts else "unknown"

                pattern_map = {
                    "particle": "contamination_zone",
                    "scratch": "mechanical_damage_zone",
                    "pattern": "lithography_hotspot",
                }

                hotspots.append({
                    "region_id": f"HS-GEO-{uuid.uuid4().hex[:6].upper()}",
                    "x": round(float(center[0]), 2),
                    "y": round(float(center[1]), 2),
                    "radius": round(radius, 2),
                    "risk_score": round(risk_score, 4),
                    "risk_level": "",
                    "pattern_type": pattern_map.get(dominant_type, "unknown"),
                    "description": f"Geometric cluster: {len(cluster_points)} defects, dominant type {dominant_type}, density {density:.4f}",
                })
        except Exception as e:
            logger.warning(f"Geometric detection failed: {e}")

        edge_defects = [d for d in defects
                        if np.sqrt(d.get("x", 0) ** 2 + d.get("y", 0) ** 2) > 150 - self._edge_proximity_threshold]
        if len(edge_defects) >= 3:
            edge_coords = np.array([[d.get("x", 0), d.get("y", 0)] for d in edge_defects])
            edge_center = np.mean(edge_coords, axis=0)
            hotspots.append({
                "region_id": f"HS-EDGE-{uuid.uuid4().hex[:6].upper()}",
                "x": round(float(edge_center[0]), 2),
                "y": round(float(edge_center[1]), 2),
                "radius": round(self._edge_proximity_threshold, 2),
                "risk_score": 0.65,
                "risk_level": "",
                "pattern_type": "edge_proximity",
                "description": f"Edge proximity zone: {len(edge_defects)} defects near wafer edge",
            })

        return hotspots

    def _ml_detection(self, defects: list) -> list:
        if not defects or self._ml_model is None:
            return []

        hotspots = []
        try:
            grid_size = 30
            wafer_radius = 150.0
            cell_size = (2 * wafer_radius) / grid_size

            grid = np.zeros((grid_size, grid_size))

            for d in defects:
                gx = int((d.get("x", 0) + wafer_radius) / cell_size)
                gy = int((d.get("y", 0) + wafer_radius) / cell_size)
                if 0 <= gx < grid_size and 0 <= gy < grid_size:
                    severity = d.get("severity", 1.0)
                    type_weight = {"particle": 1.0, "scratch": 1.5, "pattern": 2.0}.get(d.get("defect_type", ""), 1.0)
                    grid[gy][gx] += severity * type_weight

            for gy in range(grid_size):
                for gx in range(grid_size):
                    if grid[gy][gx] > 5.0:
                        wx = -wafer_radius + (gx + 0.5) * cell_size
                        wy = -wafer_radius + (gy + 0.5) * cell_size
                        dist = np.sqrt(wx ** 2 + wy ** 2)
                        if dist > wafer_radius:
                            continue

                        features = self._extract_cell_features(grid, gx, gy)
                        features_arr = np.array(features).reshape(1, -1)

                        try:
                            risk_score = float(self._ml_model.predict(features_arr)[0])
                        except Exception:
                            risk_score = min(grid[gy][gx] / 20.0, 1.0)

                        if risk_score >= self._confidence_threshold:
                            hotspots.append({
                                "region_id": f"HS-ML-{uuid.uuid4().hex[:6].upper()}",
                                "x": round(wx, 2),
                                "y": round(wy, 2),
                                "radius": round(cell_size * 1.5, 2),
                                "risk_score": round(risk_score, 4),
                                "risk_level": "",
                                "pattern_type": "ml_predicted_hotspot",
                                "description": f"ML hotspot: score {risk_score:.2f}, weighted density {grid[gy][gx]:.1f}",
                            })
        except Exception as e:
            logger.warning(f"ML detection failed: {e}")

        return hotspots

    def _extract_cell_features(self, grid: np.ndarray, gx: int, gy: int) -> list:
        h, w = grid.shape
        features = [grid[gy][gx]]

        for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]:
            ny, nx = gy + dy, gx + dx
            features.append(grid[ny][nx] if 0 <= ny < h and 0 <= nx < w else 0.0)

        local_region = grid[max(0, gy - 2):min(h, gy + 3), max(0, gx - 2):min(w, gx + 3)]
        features.append(float(np.mean(local_region)))
        features.append(float(np.std(local_region)) if local_region.size > 1 else 0.0)
        features.append(float(np.max(local_region)))

        return features

    def _merge_hotspots(self, geometric: list, ml: list) -> list:
        merged = list(geometric)
        for ml_hs in ml:
            is_duplicate = False
            for geo_hs in geometric:
                dist = np.sqrt((ml_hs["x"] - geo_hs["x"]) ** 2 + (ml_hs["y"] - geo_hs["y"]) ** 2)
                if dist < self._feature_radius:
                    is_duplicate = True
                    break
            if not is_duplicate:
                merged.append(ml_hs)
        return merged

    def _classify_risk(self, risk_score: float) -> str:
        if risk_score >= self._risk_levels.get("high", 0.8):
            return "high"
        elif risk_score >= self._risk_levels.get("medium", 0.5):
            return "medium"
        return "low"

    def get_stats(self) -> dict:
        return {
            "model_type": self._model_type,
            "ml_model_loaded": self._ml_model is not None,
            "detection_count": self._detection_count,
            "layout_enabled": self._layout_enabled,
            "false_positive_reduction_count": self._false_positive_reduction_count,
        }

    def get_layout_stats(self) -> dict:
        from .layout_analyzer import get_stats as layout_stats
        stats = layout_stats()
        stats["layout_enabled"] = self._layout_enabled
        return stats


hotspot_detector_module = HotspotDetectorModule()
