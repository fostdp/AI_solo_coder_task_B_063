import numpy as np
from datetime import datetime
from collections import Counter
import logging

logger = logging.getLogger(__name__)

FEATURE_DEFAULTS = {
    "total_defects": 0,
    "particle_ratio": 0.33,
    "scratch_ratio": 0.33,
    "pattern_ratio": 0.34,
    "avg_severity": 2.0,
    "max_severity": 5.0,
    "defect_density": 0.0,
    "spatial_spread": 0.0,
    "cluster_count": 0,
    "steps_with_defects": 0,
}


class YieldPredictor:
    def __init__(self):
        self.feature_names = [
            "total_defects",
            "particle_ratio",
            "scratch_ratio",
            "pattern_ratio",
            "avg_severity",
            "max_severity",
            "defect_density",
            "spatial_spread",
            "cluster_count",
            "steps_with_defects",
        ]
        self._model = None
        self._model_type = None
        self._ensure_model()

    def _ensure_model(self):
        try:
            import lightgbm as lgb
            self._model = lgb.Booster(model_file="yield_model.txt")
            self._model_type = "lightgbm"
            logger.info("Loaded LightGBM yield model")
            return
        except Exception:
            pass

        try:
            import xgboost as xgb
            self._model = xgb.Booster()
            self._model.load_model("yield_model.json")
            self._model_type = "xgboost"
            logger.info("Loaded XGBoost yield model")
            return
        except Exception:
            pass

        self._model = None
        self._model_type = None
        logger.info("No trained model found, using heuristic predictor")

    def _extract_features(self, wafer: dict, defects: list) -> np.ndarray:
        total_defects = len(defects)
        if total_defects == 0:
            return np.array([FEATURE_DEFAULTS[f] for f in self.feature_names], dtype=np.float64)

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
            avg_severity = FEATURE_DEFAULTS["avg_severity"]
            max_severity = FEATURE_DEFAULTS["max_severity"]

        wafer_area = np.pi * 150**2
        defect_density = total_defects / wafer_area * 1e6

        xs = [d.get("x") for d in defects if d.get("x") is not None]
        ys = [d.get("y") for d in defects if d.get("y") is not None]
        spatial_spread = (float(np.std(xs)) + float(np.std(ys))) if len(xs) > 1 else 0.0

        cluster_count = self._estimate_clusters(defects)

        steps_with_defects = len(set(d.get("step_id", "") for d in defects if d.get("step_id")))

        features = np.array([
            total_defects,
            particle_ratio,
            scratch_ratio,
            pattern_ratio,
            avg_severity,
            max_severity,
            defect_density,
            spatial_spread,
            cluster_count,
            steps_with_defects,
        ], dtype=np.float64)

        return features

    def _impute_features(self, features: np.ndarray) -> np.ndarray:
        result = features.copy()
        for i, val in enumerate(result):
            if np.isnan(val) or np.isinf(val):
                fname = self.feature_names[i] if i < len(self.feature_names) else f"feature_{i}"
                default = FEATURE_DEFAULTS.get(fname, 0.0)
                result[i] = default
                logger.warning(
                    f"Feature '{fname}' is NaN/Inf at index {i}, imputed with {default}"
                )
        return result

    def _estimate_clusters(self, defects: list) -> int:
        if len(defects) < 2:
            return len(defects)

        try:
            from sklearn.cluster import DBSCAN
            valid_defects = [d for d in defects if d.get("x") is not None and d.get("y") is not None]
            if len(valid_defects) < 2:
                return 0
            coords = np.array([[d["x"], d["y"]] for d in valid_defects])
            clustering = DBSCAN(eps=15, min_samples=3).fit(coords)
            return len(set(clustering.labels_)) - (1 if -1 in clustering.labels_ else 0)
        except Exception:
            return 1

    def predict(self, wafer: dict, defects: list) -> dict:
        features = self._extract_features(wafer, defects)
        features = self._impute_features(features)

        missing_feature_indices = []
        for i, fname in enumerate(self.feature_names):
            if features[i] == FEATURE_DEFAULTS.get(fname, 0.0) and fname in ("avg_severity", "max_severity", "spatial_spread", "cluster_count"):
                missing_feature_indices.append(fname)

        if missing_feature_indices:
            logger.warning(
                f"Wafer {wafer.get('wafer_id', '?')}: imputed missing features: {missing_feature_indices}"
            )

        if self._model is not None:
            try:
                predicted_yield, importance = self._predict_with_model(features)
                return {
                    "predicted_yield": predicted_yield,
                    "feature_importance": importance,
                    "model_used": self._model_type,
                    "imputed_features": missing_feature_indices,
                }
            except Exception as e:
                logger.warning(f"Model prediction failed, falling back to heuristic: {e}")

        predicted_yield = self._heuristic_predict(features)
        importance = dict(zip(self.feature_names, features.tolist()))
        return {
            "predicted_yield": predicted_yield,
            "feature_importance": importance,
            "model_used": "heuristic",
            "imputed_features": missing_feature_indices,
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

        total_defects = safe_features[0]
        particle_ratio = safe_features[1]
        scratch_ratio = safe_features[2]
        pattern_ratio = safe_features[3]
        avg_severity = safe_features[4]
        defect_density = safe_features[6]
        spatial_spread = safe_features[7]
        cluster_count = safe_features[8]
        steps_with_defects = safe_features[9]

        base_yield = 98.0

        defect_penalty = min(total_defects * 0.05, 20)
        pattern_penalty = pattern_ratio * 15
        scratch_penalty = scratch_ratio * 10
        severity_penalty = avg_severity * 1.5
        density_penalty = min(defect_density * 2, 10)
        cluster_penalty = min(cluster_count * 0.5, 5)
        spread_penalty = min(spatial_spread / 30, 5)
        multi_step_penalty = min(steps_with_defects * 0.3, 8)

        predicted = base_yield - (
            defect_penalty + pattern_penalty + scratch_penalty +
            severity_penalty + density_penalty + cluster_penalty +
            spread_penalty + multi_step_penalty
        )

        return max(0, min(100, round(predicted, 2)))

    def train(self, X: np.ndarray, y: np.ndarray):
        X = np.nan_to_num(X, nan=0.0)

        try:
            import lightgbm as lgb
            train_data = lgb.Dataset(X, label=y)
            params = {
                "objective": "regression",
                "metric": "rmse",
                "num_leaves": 31,
                "learning_rate": 0.05,
                "feature_fraction": 0.9,
                "verbose": -1,
            }
            self._model = lgb.train(params, train_data, num_boost_round=100)
            self._model.save_model("yield_model.txt")
            self._model_type = "lightgbm"
            logger.info("LightGBM model trained and saved")
            return
        except ImportError:
            pass
        except Exception as e:
            logger.warning(f"LightGBM training failed: {e}")

        try:
            import xgboost as xgb
            dtrain = xgb.DMatrix(X, label=y, feature_names=self.feature_names)
            params = {
                "objective": "reg:squarederror",
                "max_depth": 6,
                "learning_rate": 0.05,
                "verbosity": 0,
            }
            self._model = xgb.train(params, dtrain, num_boost_round=100)
            self._model.save_model("yield_model.json")
            self._model_type = "xgboost"
            logger.info("XGBoost model trained and saved")
            return
        except ImportError:
            logger.info("Neither LightGBM nor XGBoost available, using heuristic model")
