import numpy as np
from collections import Counter
from datetime import datetime
from sklearn.preprocessing import LabelEncoder
import logging

from services.config_loader import get_root_cause_config
from services.data_store import DataStore
from services.redis_streams import stream_bus

logger = logging.getLogger(__name__)


class RootCauseAnalyzerModule:
    def __init__(self):
        self.pattern_labels = ["random", "repeating", "clustered"]
        self._dt_model = None
        self._le = LabelEncoder()
        self._le.fit(self.pattern_labels)
        rc_cfg = get_root_cause_config()
        self._dbscan_eps = rc_cfg.get("dbscan", {}).get("eps", 20)
        self._dbscan_min_samples = rc_cfg.get("dbscan", {}).get("min_samples", 3)

    async def analyze(self, defects: list, step_info: dict) -> dict:
        pattern = self._classify_pattern(defects)

        root_equipment, root_params, confidence = self._infer_root_cause(
            defects, step_info, pattern
        )

        details = {
            "defect_count": len(defects),
            "pattern_description": self._describe_pattern(pattern),
            "spatial_stats": self._compute_spatial_stats(defects),
            "type_distribution": dict(Counter(d["defect_type"] for d in defects)),
        }

        return {
            "pattern_type": pattern,
            "root_equipment": root_equipment,
            "root_params": root_params,
            "confidence": confidence,
            "details": details,
        }

    async def analyze_and_store(self, step_id: str, time_window_hours: int = 24) -> dict:
        step_info = await DataStore.find_one_process_step({"step_id": step_id})
        if not step_info:
            return {"error": "step not found"}

        since = datetime.utcnow() - __import__("datetime").timedelta(hours=time_window_hours)
        defects = await DataStore.find_defects(
            {"step_id": step_id, "timestamp": {"$gte": since}},
            limit=50000,
        )

        if not defects:
            result = {
                "step_id": step_id,
                "pattern_type": "none",
                "root_equipment": None,
                "root_params": None,
                "confidence": 0.0,
                "details": {"message": "No defects found in time window"},
            }
            return result

        result = await self.analyze(defects, step_info)

        analysis_doc = {
            "step_id": step_id,
            "pattern_type": result["pattern_type"],
            "root_equipment": result.get("root_equipment"),
            "root_params": result.get("root_params"),
            "confidence": result["confidence"],
            "details": result.get("details"),
            "timestamp": datetime.utcnow(),
        }
        await DataStore.insert_root_cause(analysis_doc)

        await stream_bus.publish("root_cause_results", {
            "step_id": step_id,
            "pattern_type": result["pattern_type"],
            "root_equipment": result.get("root_equipment", ""),
            "confidence": str(result["confidence"]),
            "timestamp": datetime.utcnow().isoformat(),
        })

        return result

    def _classify_pattern(self, defects: list) -> str:
        if len(defects) < 3:
            return "random"

        coords = np.array([[d["x"], d["y"]] for d in defects])

        from sklearn.cluster import DBSCAN
        try:
            clustering = DBSCAN(eps=self._dbscan_eps, min_samples=self._dbscan_min_samples).fit(coords)
            labels = clustering.labels_
            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
            noise_ratio = list(labels).count(-1) / len(labels)
        except Exception:
            n_clusters = 0
            noise_ratio = 1.0

        if n_clusters >= 2 and noise_ratio < 0.3:
            return "clustered"

        angles = np.arctan2(coords[:, 1], coords[:, 0])
        angle_diffs = np.diff(np.sort(angles))
        if len(angle_diffs) > 0:
            angle_std = np.std(angle_diffs)
            if angle_std < 0.1 and len(defects) > 10:
                return "repeating"

        if self._check_repeating_positions(coords):
            return "repeating"

        return "random"

    def _check_repeating_positions(self, coords: np.ndarray) -> bool:
        if len(coords) < 6:
            return False
        rounded = np.round(coords / 5) * 5
        unique_positions = set(map(tuple, rounded.astype(int)))
        repeat_ratio = 1 - len(unique_positions) / len(coords)
        return repeat_ratio > 0.3

    def _infer_root_cause(self, defects: list, step_info: dict, pattern: str) -> tuple:
        equipment_id = step_info.get("equipment_id", "UNKNOWN")

        if self._dt_model is not None:
            try:
                features = self._build_decision_features(defects, step_info, pattern)
                X = np.array(features).reshape(1, -1)
                prediction = self._dt_model.predict(X)[0]
                confidence = float(np.max(self._dt_model.predict_proba(X)))
                root_params = self._suggest_params(pattern, step_info.get("step_name", ""), prediction)
                return prediction, root_params, confidence
            except Exception:
                pass

        prediction, confidence = self._heuristic_root_cause(defects, step_info, pattern)
        root_params = self._suggest_params(pattern, step_info.get("step_name", ""), prediction)
        return prediction, root_params, confidence

    def _heuristic_root_cause(self, defects: list, step_info: dict, pattern: str) -> tuple:
        equipment_id = step_info.get("equipment_id", "UNKNOWN")

        type_counts = Counter(d["defect_type"] for d in defects)
        dominant_type = type_counts.most_common(1)[0][0] if type_counts else "particle"

        if dominant_type == "particle":
            if pattern == "random":
                return "cleanroom_contamination", 0.70
            return f"{equipment_id}_chamber_contamination", 0.80
        elif dominant_type == "scratch":
            if pattern == "repeating":
                return f"{equipment_id}_handling_misalignment", 0.88
            return f"{equipment_id}_robot_arm_issue", 0.75
        elif dominant_type == "pattern":
            if pattern == "repeating":
                return f"{equipment_id}_mask_defect", 0.92
            elif pattern == "clustered":
                return f"{equipment_id}_focus_drift", 0.85
            return f"{equipment_id}_exposure_error", 0.72

        return equipment_id, 0.50

    def _suggest_params(self, pattern: str, step_name: str, root_cause: str) -> dict:
        if "contamination" in root_cause:
            return {
                "chamber_pressure": "check vacuum level",
                "gas_flow_rate": "verify MFC calibration",
                "cleanroom_class": "verify ISO rating",
            }
        elif "misalignment" in root_cause or "handling" in root_cause:
            return {
                "alignment_offset": "recalibrate",
                "robot_speed": "reduce and verify",
                "endpoint_detection": "check sensor",
            }
        elif "mask" in root_cause or "exposure" in root_cause:
            return {
                "exposure_dose": "verify energy setting",
                "focus_offset": "recalibrate focus",
                "mask_inspection": "inspect reticle",
            }
        elif "focus" in root_cause:
            return {
                "focus_offset": "recalibrate",
                "lens_temperature": "stabilize",
                "leveling_sensor": "check calibration",
            }
        return {
            "process_temperature": "verify setpoint",
            "gas_flow_rate": "check MFC",
            "rf_power": "verify power supply",
        }

    def _build_decision_features(self, defects: list, step_info: dict, pattern: str) -> list:
        coords = np.array([[d["x"], d["y"]] for d in defects])
        type_counts = Counter(d["defect_type"] for d in defects)
        total = len(defects)
        return [
            total,
            type_counts.get("particle", 0) / max(total, 1),
            type_counts.get("scratch", 0) / max(total, 1),
            type_counts.get("pattern", 0) / max(total, 1),
            np.mean([d.get("severity", 1) for d in defects]),
            np.std(coords[:, 0]) if len(coords) > 1 else 0,
            np.std(coords[:, 1]) if len(coords) > 1 else 0,
            self.pattern_labels.index(pattern),
            step_info.get("baseline_defect_rate", 0.01),
        ]

    def _describe_pattern(self, pattern: str) -> str:
        descriptions = {
            "random": "缺陷呈随机分布，可能由环境因素或材料问题引起",
            "repeating": "缺陷呈重复性模式，通常与设备系统性偏差相关",
            "clustered": "缺陷呈簇状聚集，通常由局部设备异常或工艺漂移导致",
        }
        return descriptions.get(pattern, "未知分布模式")

    def _compute_spatial_stats(self, defects: list) -> dict:
        if not defects:
            return {}
        coords = np.array([[d["x"], d["y"]] for d in defects])
        center = np.mean(coords, axis=0)
        distances = np.sqrt(np.sum((coords - center) ** 2, axis=1))
        return {
            "center_x": round(float(center[0]), 2),
            "center_y": round(float(center[1]), 2),
            "spread_radius": round(float(np.mean(distances)), 2),
            "max_distance": round(float(np.max(distances)), 2),
        }

    def train(self, X: np.ndarray, y: np.ndarray):
        from sklearn.tree import DecisionTreeClassifier
        rc_cfg = get_root_cause_config()
        dt_cfg = rc_cfg.get("decision_tree", {})
        self._dt_model = DecisionTreeClassifier(
            max_depth=dt_cfg.get("max_depth", 8),
            min_samples_split=dt_cfg.get("min_samples_split", 5),
            min_samples_leaf=dt_cfg.get("min_samples_leaf", 2),
            random_state=dt_cfg.get("random_state", 42),
        )
        self._dt_model.fit(X, y)


root_cause_analyzer_module = RootCauseAnalyzerModule()
