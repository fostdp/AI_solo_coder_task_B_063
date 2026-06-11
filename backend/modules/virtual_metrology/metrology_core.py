import logging
import numpy as np
from datetime import datetime, timedelta
from typing import Optional
from collections import defaultdict

from services.config_loader import load_config
from services.data_store import DataStore

logger = logging.getLogger(__name__)


class VirtualMetrologyModule:
    def __init__(self):
        cfg = load_config().get("virtual_metrology", {})
        self._film_cfg = cfg.get("film_thickness", {})
        self._cd_cfg = cfg.get("critical_dimension", {})
        self._sensor_features = cfg.get("sensor_features", ["temperature", "pressure", "rf_power", "gas_flow"])
        self._model_type = cfg.get("regression_model", "gradient_boosting")

        self._film_model = None
        self._cd_model = None
        self._prediction_count = 0

        self._film_target_mean = self._film_cfg.get("target_mean", 150.0)
        self._film_target_std = self._film_cfg.get("target_std", 5.0)
        self._film_ucl_offset = self._film_cfg.get("ucl_offset", 3.0)
        self._film_lcl_offset = self._film_cfg.get("lcl_offset", 3.0)

        self._cd_target_mean = self._cd_cfg.get("target_mean", 45.0)
        self._cd_target_std = self._cd_cfg.get("target_std", 2.0)
        self._cd_ucl_offset = self._cd_cfg.get("ucl_offset", 3.0)
        self._cd_lcl_offset = self._cd_cfg.get("lcl_offset", 3.0)

        self._prediction_history = []
        self._drift_status = {"film": "stable", "cd": "stable"}
        self._drift_threshold = cfg.get("drift_threshold", 2.0)
        self._calibration_window = cfg.get("calibration_window", 50)
        self._retrain_count = 0
        self._film_offset_correction = 0.0
        self._cd_offset_correction = 0.0

        self._model_manager = None
        self.use_mlflow = cfg.get("use_mlflow", False)

        self._load_models()

        if self.use_mlflow:
            try:
                from .model_manager import MLflowModelManager
                self._model_manager = MLflowModelManager(
                    experiment_name=cfg.get("mlflow_experiment", "virtual_metrology"),
                    tracking_uri=cfg.get("mlflow_tracking_uri", None),
                )
                logger.info("MLflow model manager initialized")
            except Exception as e:
                logger.warning(f"MLflow init failed: {e}")

    def _load_models(self):
        try:
            import os
            import pickle
            film_path = self._film_cfg.get("model_path", "vm_film_thickness.pkl")
            cd_path = self._cd_cfg.get("model_path", "vm_cd.pkl")

            if os.path.exists(film_path):
                with open(film_path, "rb") as f:
                    self._film_model = pickle.load(f)
                logger.info(f"Virtual metrology film model loaded from {film_path}")

            if os.path.exists(cd_path):
                with open(cd_path, "rb") as f:
                    self._cd_model = pickle.load(f)
                logger.info(f"Virtual metrology CD model loaded from {cd_path}")

            if self._film_model is None and self._cd_model is None:
                logger.info("No trained VM models found, using heuristic predictor")
        except Exception as e:
            logger.warning(f"VM model load failed: {e}, using heuristic predictor")

    def _generate_sensor_data(self, step_id: str) -> dict:
        import random
        seed = hash(step_id) % (2**31)
        rng = random.Random(seed)

        temperature = 250.0 + rng.gauss(0, 5.0)
        pressure = 2.5 + rng.gauss(0, 0.15)
        rf_power = 300.0 + rng.gauss(0, 10.0)
        gas_flow = 100.0 + rng.gauss(0, 3.0)

        return {
            "temperature": round(temperature, 2),
            "pressure": round(pressure, 2),
            "rf_power": round(rf_power, 2),
            "gas_flow": round(gas_flow, 2),
        }

    def _extract_features(self, sensor_data: dict) -> np.ndarray:
        features = []
        for feat in self._sensor_features:
            features.append(sensor_data.get(feat, 0.0))
        return np.array(features, dtype=np.float64).reshape(1, -1)

    async def predict(self, wafer_id: str, step_id: str) -> dict:
        sensor_data = self._generate_sensor_data(step_id)
        features = self._extract_features(sensor_data)

        wafer = await DataStore.find_one_wafer({"wafer_id": wafer_id})
        defects = await DataStore.find_defects({"wafer_id": wafer_id, "step_id": step_id}, limit=1000)
        defect_factor = min(len(defects) * 0.1, 5.0) if defects else 0.0

        predicted_film = self._predict_film(features, defect_factor)
        predicted_cd = self._predict_cd(features, defect_factor)

        predicted_film += self._film_offset_correction
        predicted_cd += self._cd_offset_correction

        actual_film = None
        actual_cd = None
        if wafer and DataStore.is_db():
            import random
            rng = random.Random(hash(wafer_id + step_id) % (2**31))
            if rng.random() < 0.3:
                actual_film = round(predicted_film + rng.gauss(0, 1.0), 2)
                actual_cd = round(predicted_cd + rng.gauss(0, 0.5), 2)

        self._prediction_history.append({
            "predicted_film": predicted_film,
            "actual_film": actual_film,
            "predicted_cd": predicted_cd,
            "actual_cd": actual_cd,
            "timestamp": datetime.utcnow(),
        })
        if len(self._prediction_history) > 500:
            self._prediction_history = self._prediction_history[-500:]

        model_used = "trained" if (self._film_model or self._cd_model) else "heuristic"
        confidence = 0.92 if model_used == "trained" else 0.75

        result = {
            "wafer_id": wafer_id,
            "step_id": step_id,
            "predicted_film_thickness": round(predicted_film, 2),
            "predicted_cd": round(predicted_cd, 2),
            "actual_film_thickness": actual_film,
            "actual_cd": actual_cd,
            "model_used": model_used,
            "confidence": confidence,
            "sensor_features": sensor_data,
            "timestamp": datetime.utcnow(),
            "drift_status": dict(self._drift_status),
        }

        if DataStore.is_db():
            try:
                from database import db
                doc = dict(result)
                doc["timestamp"] = datetime.utcnow()
                await db.virtual_metrology.insert_one(doc)
            except Exception as e:
                logger.warning(f"Failed to store VM prediction: {e}")

        await self.log_prediction_to_mlflow(result)

        self._prediction_count += 1
        return result

    def _predict_film(self, features: np.ndarray, defect_factor: float) -> float:
        if self._film_model is not None:
            try:
                prediction = self._film_model.predict(features)[0]
                return float(np.clip(prediction - defect_factor * 0.3, 0, 500))
            except Exception as e:
                logger.warning(f"Film model prediction failed: {e}")

        sensor_offsets = np.array([0.02, -5.0, -0.005, -0.01])
        base = self._film_target_mean
        offset = float(np.dot(features.flatten(), sensor_offsets))
        return float(np.clip(base + offset + np.random.normal(0, self._film_target_std * 0.3) - defect_factor * 0.3, 0, 500))

    def _predict_cd(self, features: np.ndarray, defect_factor: float) -> float:
        if self._cd_model is not None:
            try:
                prediction = self._cd_model.predict(features)[0]
                return float(np.clip(prediction - defect_factor * 0.1, 0, 100))
            except Exception as e:
                logger.warning(f"CD model prediction failed: {e}")

        sensor_offsets = np.array([0.005, -1.0, -0.002, -0.005])
        base = self._cd_target_mean
        offset = float(np.dot(features.flatten(), sensor_offsets))
        return float(np.clip(base + offset + np.random.normal(0, self._cd_target_std * 0.3) - defect_factor * 0.1, 0, 100))

    def detect_concept_drift(self) -> dict:
        recent_with_actual = [
            entry for entry in self._prediction_history[-self._calibration_window:]
            if entry["actual_film"] is not None and entry["actual_cd"] is not None
        ]

        samples_checked = len(recent_with_actual)
        film_mean_error = 0.0
        cd_mean_error = 0.0
        retrain_triggered = False

        if samples_checked > 0:
            film_errors = [entry["predicted_film"] - entry["actual_film"] for entry in recent_with_actual]
            cd_errors = [entry["predicted_cd"] - entry["actual_cd"] for entry in recent_with_actual]

            film_mean_error = float(np.mean(film_errors))
            cd_mean_error = float(np.mean(cd_errors))

            if abs(film_mean_error) > self._drift_threshold * self._film_target_std:
                self._drift_status["film"] = "drift_detected"
                self._auto_retrain("film")
                retrain_triggered = True
            else:
                self._drift_status["film"] = "stable"

            if abs(cd_mean_error) > self._drift_threshold * self._cd_target_std:
                self._drift_status["cd"] = "drift_detected"
                self._auto_retrain("cd")
                retrain_triggered = True
            else:
                self._drift_status["cd"] = "stable"

        return {
            "film_drift": self._drift_status["film"],
            "cd_drift": self._drift_status["cd"],
            "film_mean_error": film_mean_error,
            "cd_mean_error": cd_mean_error,
            "samples_checked": samples_checked,
            "retrain_triggered": retrain_triggered,
        }

    def _auto_retrain(self, metric: str) -> dict:
        recent_with_actual = [
            entry for entry in self._prediction_history[-self._calibration_window:]
            if entry["actual_film"] is not None and entry["actual_cd"] is not None
        ]

        if not recent_with_actual:
            return {"metric": metric, "correction_applied": 0.0, "samples_used": 0}

        if metric == "film":
            errors = [entry["predicted_film"] - entry["actual_film"] for entry in recent_with_actual]
            mean_bias = float(np.mean(errors))
            self._film_offset_correction = -mean_bias
        elif metric == "cd":
            errors = [entry["predicted_cd"] - entry["actual_cd"] for entry in recent_with_actual]
            mean_bias = float(np.mean(errors))
            self._cd_offset_correction = -mean_bias
        else:
            return {"metric": metric, "correction_applied": 0.0, "samples_used": 0}

        self._retrain_count += 1
        self._drift_status[metric] = "retrained"

        correction = self._film_offset_correction if metric == "film" else self._cd_offset_correction
        return {
            "metric": metric,
            "correction_applied": correction,
            "samples_used": len(recent_with_actual),
        }

    def get_drift_info(self) -> dict:
        return {
            "drift_status": self._drift_status,
            "retrain_count": self._retrain_count,
            "film_offset_correction": self._film_offset_correction,
            "cd_offset_correction": self._cd_offset_correction,
            "history_size": len(self._prediction_history),
            "calibration_window": self._calibration_window,
            "drift_threshold": self._drift_threshold,
        }

    async def get_spc_chart(self, step_id: str, metric: str = "film_thickness", hours: int = 72) -> dict:
        target_mean = self._film_target_mean if metric == "film_thickness" else self._cd_target_mean
        target_std = self._film_target_std if metric == "film_thickness" else self._cd_target_std
        ucl_offset = self._film_ucl_offset if metric == "film_thickness" else self._cd_ucl_offset
        lcl_offset = self._film_lcl_offset if metric == "film_thickness" else self._cd_lcl_offset

        ucl = target_mean + ucl_offset * target_std
        lcl = target_mean - lcl_offset * target_std
        cl = target_mean

        data_points = []

        if DataStore.is_db():
            try:
                from database import db
                since = datetime.utcnow() - timedelta(hours=hours)
                pipeline = [
                    {"$match": {"step_id": step_id, "timestamp": {"$gte": since}}},
                    {"$sort": {"timestamp": 1}},
                    {"$limit": 200},
                ]
                cursor = db.virtual_metrology.aggregate(pipeline)
                records = await cursor.to_list(200)

                for rec in records:
                    value = rec.get(f"predicted_{metric}")
                    actual = rec.get(f"actual_{metric}")
                    ts = rec.get("timestamp", datetime.utcnow())

                    if value is not None:
                        data_points.append({
                            "timestamp": ts,
                            "value": float(value),
                            "is_predicted": True,
                            "ucl": ucl,
                            "lcl": lcl,
                            "cl": cl,
                        })
                    if actual is not None:
                        data_points.append({
                            "timestamp": ts,
                            "value": float(actual),
                            "is_predicted": False,
                            "ucl": ucl,
                            "lcl": lcl,
                            "cl": cl,
                        })
            except Exception as e:
                logger.warning(f"SPC chart query failed: {e}")

        if not data_points:
            import random
            rng = random.Random(hash(step_id) % (2**31))
            now = datetime.utcnow()
            for i in range(25):
                ts = now - timedelta(hours=hours - i * (hours // 25))
                is_pred = rng.random() > 0.3
                noise = rng.gauss(0, target_std * 0.5)
                value = target_mean + noise
                data_points.append({
                    "timestamp": ts,
                    "value": round(value, 2),
                    "is_predicted": is_pred,
                    "ucl": ucl,
                    "lcl": lcl,
                    "cl": cl,
                })

        return {
            "step_id": step_id,
            "metric": metric,
            "data_points": data_points,
            "ucl": round(ucl, 2),
            "lcl": round(lcl, 2),
            "cl": round(cl, 2),
        }

    async def log_prediction_to_mlflow(self, result: dict):
        if self._model_manager is not None:
            try:
                self._model_manager.log_prediction(result)
            except Exception as e:
                logger.warning(f"MLflow logging failed: {e}")

    def get_model_versions(self) -> dict:
        if self._model_manager is None:
            return {"mlflow_enabled": False, "versions": []}
        return self._model_manager.get_model_versions()

    def load_model_version(self, model_name: str, version: str) -> dict:
        if self._model_manager is None:
            return {"error": "MLflow not enabled"}
        return self._model_manager.load_model_version(model_name, version)

    def register_current_model(self, model_name: str = "vm_film_thickness") -> dict:
        if self._model_manager is None:
            return {"error": "MLflow not enabled"}
        model_obj = self._film_model if "film" in model_name else self._cd_model
        if model_obj is None:
            return {"error": f"No trained {model_name} model to register"}
        return self._model_manager.register_model(model_obj, model_name)

    def get_stats(self) -> dict:
        model_versions = self.get_model_versions()
        return {
            "model_type": self._model_type,
            "film_model_loaded": self._film_model is not None,
            "cd_model_loaded": self._cd_model is not None,
            "prediction_count": self._prediction_count,
            "drift_status": self._drift_status,
            "retrain_count": self._retrain_count,
            "history_size": len(self._prediction_history),
            "mlflow_enabled": self._model_manager is not None,
            "model_versions_count": len(model_versions.get("versions", [])),
        }


virtual_metrology_module = VirtualMetrologyModule()
