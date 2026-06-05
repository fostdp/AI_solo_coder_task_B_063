import numpy as np
from datetime import datetime
from collections import Counter
import logging

from services.config_loader import (
    get_feature_names, get_feature_defaults, get_yield_model_config,
)
from services.data_store import DataStore
from services.redis_streams import stream_bus

logger = logging.getLogger(__name__)


class YieldPredictorModule:
    def __init__(self):
        self.feature_names = get_feature_names()
        self.feature_defaults = get_feature_defaults()
        self._model = None
        self._model_type = None
        self._ensure_model()

    def _ensure_model(self):
        model_cfg = get_yield_model_config()

        try:
            import lightgbm as lgb
            model_file = model_cfg.get("lightgbm", {}).get("model_file", "yield_model.txt")
            self._model = lgb.Booster(model_file=model_file)
            self._model_type = "lightgbm"
            logger.info("YieldPredictor: loaded LightGBM model")
            return
        except Exception:
            pass

        try:
            import xgboost as xgb
            model_file = model_cfg.get("xgboost", {}).get("model_file", "yield_model.json")
            self._model = xgb.Booster()
            self._model.load_model(model_file)
            self._model_type = "xgboost"
            logger.info("YieldPredictor: loaded XGBoost model")
            return
        except Exception:
            pass

        self._model = None
        self._model_type = None
        logger.info("YieldPredictor: no trained model, using heuristic")

    def _extract_features(self, wafer: dict, defects: list) -> tuple[np.ndarray, list[str]]:
        total_defects = len(defects)
        imputed = []
        defaults = self.feature_defaults

        if total_defects == 0:
            feat_arr = np.array([defaults[f] for f in self.feature_names], dtype=np.float64)
            return feat_arr, list(self.feature_names)

        type_counts = Counter(d.get("defect_type", "particle") for d in defects)
        particle_ratio = type_counts.get("particle", 0) / total_defects
        scratch_ratio = type_counts.get("scratch", 0) / total_defects
        pattern_ratio = type_counts.get("pattern", 0) / total_defects

        severities = [d.get("severity", 1.0) for d in defects]
        valid_severities = [s for s in severities if s is not None and not np.isnan(s)]
        if valid_severities:
            avg_severity = float(np.mean(valid_severities))
            max_severity = float(np.max(valid_severities))
        else:
            avg_severity = defaults["avg_severity"]
            max_severity = defaults["max_severity"]
            imputed.extend(["avg_severity", "max_severity"])

        wafer_area = np.pi * 150**2
        defect_density = total_defects / wafer_area * 1e6

        xs = [d.get("x") for d in defects if d.get("x") is not None]
        ys = [d.get("y") for d in defects if d.get("y") is not None]
        if len(xs) > 1:
            spatial_spread = float(np.std(xs)) + float(np.std(ys))
        else:
            spatial_spread = defaults["spatial_spread"]
            imputed.append("spatial_spread")

        cluster_count = self._estimate_clusters(defects)
        if cluster_count <= 0 and total_defects > 0:
            imputed.append("cluster_count")
            cluster_count = defaults["cluster_count"]

        steps_with_defects = len(set(d.get("step_id", "") for d in defects if d.get("step_id")))

        feature_map = {
            "total_defects": total_defects,
            "particle_ratio": particle_ratio,
            "scratch_ratio": scratch_ratio,
            "pattern_ratio": pattern_ratio,
            "avg_severity": avg_severity,
            "max_severity": max_severity,
            "defect_density": defect_density,
            "spatial_spread": spatial_spread,
            "cluster_count": cluster_count,
            "steps_with_defects": steps_with_defects,
        }

        feat_arr = np.array([feature_map[f] for f in self.feature_names], dtype=np.float64)
        return feat_arr, imputed

    def _impute_features(self, features: np.ndarray, imputed: list[str]) -> np.ndarray:
        result = features.copy()
        for i, val in enumerate(result):
            if np.isnan(val) or np.isinf(val):
                fname = self.feature_names[i] if i < len(self.feature_names) else f"feature_{i}"
                default = self.feature_defaults.get(fname, 0.0)
                result[i] = default
                if fname not in imputed:
                    imputed.append(fname)
                logger.warning(f"Feature '{fname}' is NaN/Inf, imputed with {default}")
        return result

    def _estimate_clusters(self, defects: list) -> int:
        if len(defects) < 2:
            return len(defects)
        try:
            from sklearn.cluster import DBSCAN
            from services.config_loader import get_root_cause_config
            rc_cfg = get_root_cause_config()
            eps = rc_cfg.get("dbscan", {}).get("eps", 20)
            min_samples = rc_cfg.get("dbscan", {}).get("min_samples", 3)
            valid = [d for d in defects if d.get("x") is not None and d.get("y") is not None]
            if len(valid) < 2:
                return 0
            coords = np.array([[d["x"], d["y"]] for d in valid])
            clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(coords)
            return len(set(clustering.labels_)) - (1 if -1 in clustering.labels_ else 0)
        except Exception:
            return 1

    async def predict(self, wafer: dict, defects: list) -> dict:
        features, imputed = self._extract_features(wafer, defects)
        features = self._impute_features(features, imputed)

        if imputed:
            logger.warning(f"Wafer {wafer.get('wafer_id', '?')}: imputed features: {imputed}")

        if self._model is not None:
            try:
                predicted_yield, importance = self._predict_with_model(features)
                return {
                    "predicted_yield": predicted_yield,
                    "feature_importance": importance,
                    "model_used": self._model_type,
                    "imputed_features": imputed,
                }
            except Exception as e:
                logger.warning(f"Model prediction failed, falling back to heuristic: {e}")

        predicted_yield = self._heuristic_predict(features)
        importance = dict(zip(self.feature_names, features.tolist()))
        return {
            "predicted_yield": predicted_yield,
            "feature_importance": importance,
            "model_used": "heuristic",
            "imputed_features": imputed,
        }

    def _predict_with_model(self, features: np.ndarray) -> tuple:
        if self._model_type == "lightgbm":
            import lightgbm as lgb
            prediction = self._model.predict(features.reshape(1, -1))[0]
            predicted_yield = float(np.clip(prediction, 0, 100))
            importance = dict(zip(
                self.feature_names,
                self._model.feature_importance("gain").tolist()
            ))
            return predicted_yield, importance

        elif self._model_type == "xgboost":
            import xgboost as xgb
            dmatrix = xgb.DMatrix(features.reshape(1, -1), feature_names=self.feature_names)
            prediction = self._model.predict(dmatrix)[0]
            predicted_yield = float(np.clip(prediction, 0, 100))
            importance_scores = self._model.get_score(importance_type="gain")
            importance = {f: importance_scores.get(f, 0.0) for f in self.feature_names}
            return predicted_yield, importance

        raise RuntimeError(f"Unknown model type: {self._model_type}")

    def _heuristic_predict(self, features: np.ndarray) -> float:
        safe_features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

        feat_map = {}
        for i, fname in enumerate(self.feature_names):
            feat_map[fname] = safe_features[i]

        base_yield = 98.0
        defect_penalty = min(feat_map.get("total_defects", 0) * 0.05, 20)
        pattern_penalty = feat_map.get("pattern_ratio", 0) * 15
        scratch_penalty = feat_map.get("scratch_ratio", 0) * 10
        severity_penalty = feat_map.get("avg_severity", 0) * 1.5
        density_penalty = min(feat_map.get("defect_density", 0) * 2, 10)
        cluster_penalty = min(feat_map.get("cluster_count", 0) * 0.5, 5)
        spread_penalty = min(feat_map.get("spatial_spread", 0) / 30, 5)
        multi_step_penalty = min(feat_map.get("steps_with_defects", 0) * 0.3, 8)

        predicted = base_yield - (
            defect_penalty + pattern_penalty + scratch_penalty +
            severity_penalty + density_penalty + cluster_penalty +
            spread_penalty + multi_step_penalty
        )
        return max(0, min(100, round(predicted, 2)))

    async def predict_and_store(self, wafer_id: str) -> dict:
        wafer = await DataStore.find_one_wafer({"wafer_id": wafer_id})
        if not wafer:
            return {"error": "wafer not found"}

        defects = await DataStore.find_defects({"wafer_id": wafer_id}, limit=10000)
        result = await self.predict(wafer, defects)

        is_risk = result["predicted_yield"] < 90.0

        prediction_doc = {
            "wafer_id": wafer_id,
            "predicted_yield": result["predicted_yield"],
            "is_risk": is_risk,
            "feature_importance": result.get("feature_importance"),
            "model_used": result.get("model_used"),
            "imputed_features": result.get("imputed_features"),
            "timestamp": datetime.utcnow(),
        }
        await DataStore.insert_yield_prediction(prediction_doc)

        status = "risk" if is_risk else wafer.get("status", "in_process")
        await DataStore.update_wafer(wafer_id, {
            "predicted_yield": result["predicted_yield"],
            "status": status,
            "updated_at": datetime.utcnow(),
        })

        await stream_bus.publish("yield_predictions", {
            "wafer_id": wafer_id,
            "batch_id": wafer.get("batch_id", ""),
            "predicted_yield": str(result["predicted_yield"]),
            "is_risk": str(is_risk),
            "model_used": result.get("model_used", "heuristic"),
            "timestamp": datetime.utcnow().isoformat(),
        })

        return result

    def train(self, X: np.ndarray, y: np.ndarray):
        X = np.nan_to_num(X, nan=0.0)
        model_cfg = get_yield_model_config()

        try:
            import lightgbm as lgb
            lgb_cfg = model_cfg.get("lightgbm", {}).get("training", {})
            train_data = lgb.Dataset(X, label=y)
            params = {
                "objective": lgb_cfg.get("objective", "regression"),
                "metric": lgb_cfg.get("metric", "rmse"),
                "num_leaves": lgb_cfg.get("num_leaves", 31),
                "learning_rate": lgb_cfg.get("learning_rate", 0.05),
                "feature_fraction": lgb_cfg.get("feature_fraction", 0.9),
                "verbose": lgb_cfg.get("verbose", -1),
            }
            num_round = lgb_cfg.get("num_boost_round", 100)
            self._model = lgb.train(params, train_data, num_boost_round=num_round)
            model_file = model_cfg.get("lightgbm", {}).get("model_file", "yield_model.txt")
            self._model.save_model(model_file)
            self._model_type = "lightgbm"
            logger.info("YieldPredictor: LightGBM trained and saved")
            return
        except ImportError:
            pass
        except Exception as e:
            logger.warning(f"LightGBM training failed: {e}")

        try:
            import xgboost as xgb
            xgb_cfg = model_cfg.get("xgboost", {}).get("training", {})
            dtrain = xgb.DMatrix(X, label=y, feature_names=self.feature_names)
            params = {
                "objective": xgb_cfg.get("objective", "reg:squarederror"),
                "max_depth": xgb_cfg.get("max_depth", 6),
                "learning_rate": xgb_cfg.get("learning_rate", 0.05),
                "verbosity": xgb_cfg.get("verbosity", 0),
            }
            num_round = xgb_cfg.get("num_boost_round", 100)
            self._model = xgb.train(params, dtrain, num_boost_round=num_round)
            model_file = model_cfg.get("xgboost", {}).get("model_file", "yield_model.json")
            self._model.save_model(model_file)
            self._model_type = "xgboost"
            logger.info("YieldPredictor: XGBoost trained and saved")
            return
        except ImportError:
            logger.info("Neither LightGBM nor XGBoost available, using heuristic model")


yield_predictor_module = YieldPredictorModule()
