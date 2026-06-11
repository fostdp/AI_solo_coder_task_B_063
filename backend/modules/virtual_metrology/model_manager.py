import logging
import os
from typing import Optional, List
from datetime import datetime

logger = logging.getLogger(__name__)


class MLflowModelManager:
    def __init__(self, experiment_name: str = "virtual_metrology",
                 tracking_uri: Optional[str] = None):
        self._experiment_name = experiment_name
        self._tracking_uri = tracking_uri
        self._mlflow = None
        self._initialized = False
        self._prediction_count = 0
        self._registered_models = {}
        self._init_mlflow()

    def _init_mlflow(self):
        try:
            import mlflow
            self._mlflow = mlflow
            if self._tracking_uri:
                mlflow.set_tracking_uri(self._tracking_uri)
            try:
                mlflow.set_experiment(self._experiment_name)
            except Exception:
                mlflow.create_experiment(self._experiment_name)
            self._initialized = True
            logger.info(f"MLflow initialized: experiment={self._experiment_name}")
        except ImportError:
            logger.info("mlflow not installed, model versioning unavailable")
        except Exception as e:
            logger.warning(f"MLflow init failed: {e}")

    def is_ready(self) -> bool:
        return self._initialized

    def log_prediction(self, result: dict):
        if not self._initialized:
            return
        try:
            with self._mlflow.start_run(run_name=f"predict_{self._prediction_count}", nested=True):
                self._mlflow.log_metric("predicted_film", result.get("predicted_film_thickness", 0))
                self._mlflow.log_metric("predicted_cd", result.get("predicted_cd", 0))
                self._mlflow.log_metric("confidence", result.get("confidence", 0))
                drift = result.get("drift_status", {})
                self._mlflow.log_param("film_drift", drift.get("film", "unknown"))
                self._mlflow.log_param("cd_drift", drift.get("cd", "unknown"))
            self._prediction_count += 1
        except Exception as e:
            logger.warning(f"MLflow log_prediction failed: {e}")

    def register_model(self, model_obj, model_name: str) -> dict:
        if not self._initialized:
            return {"error": "MLflow not initialized"}
        try:
            import tempfile
            import pickle
            with self._mlflow.start_run(run_name=f"register_{model_name}"):
                tmp_dir = tempfile.mkdtemp()
                model_path = os.path.join(tmp_dir, f"{model_name}.pkl")
                with open(model_path, "wb") as f:
                    pickle.dump(model_obj, f)
                self._mlflow.log_artifact(model_path, "models")
                self._mlflow.sklearn.log_model(model_obj, model_name)
                run_id = self._mlflow.active_run().info.run_id
                model_uri = f"runs:/{run_id}/{model_name}"
                try:
                    mv = self._mlflow.register_model(model_uri, model_name)
                    version = mv.version
                except Exception:
                    version = "latest"
                self._registered_models[model_name] = {
                    "run_id": run_id,
                    "version": version,
                    "registered_at": datetime.utcnow().isoformat(),
                }
                return {"model_name": model_name, "version": version, "run_id": run_id, "status": "registered"}
        except Exception as e:
            logger.warning(f"Model registration failed: {e}")
            return {"error": str(e)}

    def load_model_version(self, model_name: str, version: str) -> dict:
        if not self._initialized:
            return {"error": "MLflow not initialized"}
        try:
            model_uri = f"models:/{model_name}/{version}"
            loaded_model = self._mlflow.sklearn.load_model(model_uri)
            self._registered_models[model_name] = {
                "version": version,
                "loaded_at": datetime.utcnow().isoformat(),
            }
            return {"model_name": model_name, "version": version, "status": "loaded", "model": loaded_model}
        except Exception as e:
            logger.warning(f"Model version load failed: {e}")
            return {"error": str(e)}

    def get_model_versions(self) -> dict:
        versions = []
        if self._initialized:
            try:
                client = self._mlflow.tracking.MlflowClient()
                for name, info in self._registered_models.items():
                    versions.append({
                        "model_name": name,
                        "version": info.get("version", "unknown"),
                        "run_id": info.get("run_id", "unknown"),
                    })
                try:
                    registered = client.search_registered_models()
                    for rm in registered:
                        for mv in rm.latest_versions:
                            versions.append({
                                "model_name": mv.name,
                                "version": mv.version,
                                "run_id": mv.run_id,
                                "status": mv.status,
                            })
                except Exception:
                    pass
            except Exception:
                pass
        return {"mlflow_enabled": self._initialized, "versions": versions}

    def get_stats(self) -> dict:
        return {
            "mlflow_enabled": self._initialized,
            "experiment_name": self._experiment_name,
            "prediction_count": self._prediction_count,
            "registered_models": list(self._registered_models.keys()),
        }
