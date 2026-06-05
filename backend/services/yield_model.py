import numpy as np
from datetime import datetime
from collections import Counter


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
        self._ensure_model()

    def _ensure_model(self):
        try:
            import lightgbm as lgb
            self._model = lgb.Booster(model_file="yield_model.txt")
        except Exception:
            self._model = None

    def _extract_features(self, wafer: dict, defects: list) -> np.ndarray:
        total_defects = len(defects)
        if total_defects == 0:
            return np.zeros(len(self.feature_names))

        type_counts = Counter(d["defect_type"] for d in defects)
        particle_ratio = type_counts.get("particle", 0) / total_defects
        scratch_ratio = type_counts.get("scratch", 0) / total_defects
        pattern_ratio = type_counts.get("pattern", 0) / total_defects

        severities = [d.get("severity", 1.0) for d in defects]
        avg_severity = np.mean(severities)
        max_severity = np.max(severities)

        wafer_area = np.pi * 150**2
        defect_density = total_defects / wafer_area * 1e6

        xs = [d["x"] for d in defects]
        ys = [d["y"] for d in defects]
        spatial_spread = np.std(xs) + np.std(ys) if len(xs) > 1 else 0

        cluster_count = self._estimate_clusters(defects)

        steps_with_defects = len(set(d["step_id"] for d in defects))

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
        ])

        return features

    def _estimate_clusters(self, defects: list) -> int:
        if len(defects) < 2:
            return len(defects)

        from sklearn.cluster import DBSCAN
        coords = np.array([[d["x"], d["y"]] for d in defects])
        try:
            clustering = DBSCAN(eps=15, min_samples=3).fit(coords)
            return len(set(clustering.labels_)) - (1 if -1 in clustering.labels_ else 0)
        except Exception:
            return 1

    def predict(self, wafer: dict, defects: list) -> dict:
        features = self._extract_features(wafer, defects)

        if self._model is not None:
            try:
                import lightgbm as lgb
                prediction = self._model.predict(features.reshape(1, -1))[0]
                predicted_yield = float(np.clip(prediction, 0, 100))

                importance = dict(zip(
                    self.feature_names,
                    self._model.feature_importance("gain").tolist()
                ))
                return {
                    "predicted_yield": predicted_yield,
                    "feature_importance": importance,
                }
            except Exception:
                pass

        predicted_yield = self._heuristic_predict(features)
        importance = dict(zip(self.feature_names, features.tolist()))

        return {
            "predicted_yield": predicted_yield,
            "feature_importance": importance,
        }

    def _heuristic_predict(self, features: np.ndarray) -> float:
        total_defects = features[0]
        particle_ratio = features[1]
        scratch_ratio = features[2]
        pattern_ratio = features[3]
        avg_severity = features[4]
        defect_density = features[6]
        spatial_spread = features[7]
        cluster_count = features[8]
        steps_with_defects = features[9]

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
        except ImportError:
            print("LightGBM not available, using heuristic model")
