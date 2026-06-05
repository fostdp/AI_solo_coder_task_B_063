import yaml
import os
import logging

logger = logging.getLogger(__name__)

_config_cache = None

CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "model_config.yaml")


def load_config() -> dict:
    global _config_cache
    if _config_cache is not None:
        return _config_cache

    if not os.path.exists(CONFIG_PATH):
        logger.warning(f"Config file not found: {CONFIG_PATH}, using defaults")
        _config_cache = _default_config()
        return _config_cache

    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            _config_cache = yaml.safe_load(f)
        logger.info(f"Loaded config from {CONFIG_PATH}")
        return _config_cache
    except Exception as e:
        logger.error(f"Failed to load config: {e}, using defaults")
        _config_cache = _default_config()
        return _config_cache


def reload_config() -> dict:
    global _config_cache
    _config_cache = None
    return load_config()


def get_feature_config() -> list[dict]:
    cfg = load_config()
    return cfg.get("features", _default_config()["features"])


def get_feature_names() -> list[str]:
    return [f["name"] for f in get_feature_config()]


def get_feature_defaults() -> dict[str, float]:
    return {f["name"]: f["default"] for f in get_feature_config()}


def get_yield_model_config() -> dict:
    cfg = load_config()
    return cfg.get("yield_model", _default_config()["yield_model"])


def get_root_cause_config() -> dict:
    cfg = load_config()
    return cfg.get("root_cause", _default_config()["root_cause"])


def get_redis_config() -> dict:
    cfg = load_config()
    redis_cfg = cfg.get("redis", _default_config()["redis"])
    env_url = os.getenv("REDIS_URL")
    if env_url:
        redis_cfg["url"] = env_url
    return redis_cfg


def get_stream_config() -> dict:
    cfg = load_config()
    return cfg.get("streams", _default_config()["streams"])


def get_alarm_config() -> dict:
    cfg = load_config()
    return cfg.get("alarm", _default_config()["alarm"])


def get_mqtt_config() -> dict:
    cfg = load_config()
    mqtt_cfg = cfg.get("mqtt", _default_config()["mqtt"])
    env_host = os.getenv("MQTT_BROKER_HOST")
    if env_host:
        mqtt_cfg["broker_host"] = env_host
    env_port = os.getenv("MQTT_BROKER_PORT")
    if env_port:
        mqtt_cfg["broker_port"] = int(env_port)
    return mqtt_cfg


def _default_config() -> dict:
    return {
        "features": [
            {"name": "total_defects", "default": 0, "type": "int"},
            {"name": "particle_ratio", "default": 0.33, "type": "float"},
            {"name": "scratch_ratio", "default": 0.33, "type": "float"},
            {"name": "pattern_ratio", "default": 0.34, "type": "float"},
            {"name": "avg_severity", "default": 2.0, "type": "float"},
            {"name": "max_severity", "default": 5.0, "type": "float"},
            {"name": "defect_density", "default": 0.0, "type": "float"},
            {"name": "spatial_spread", "default": 0.0, "type": "float"},
            {"name": "cluster_count", "default": 0, "type": "int"},
            {"name": "steps_with_defects", "default": 0, "type": "int"},
        ],
        "yield_model": {
            "lightgbm": {
                "model_file": "yield_model.txt",
                "training": {
                    "objective": "regression", "metric": "rmse",
                    "num_leaves": 31, "learning_rate": 0.05,
                    "feature_fraction": 0.9, "verbose": -1, "num_boost_round": 100,
                },
            },
            "xgboost": {
                "model_file": "yield_model.json",
                "training": {
                    "objective": "reg:squarederror", "max_depth": 6,
                    "learning_rate": 0.05, "verbosity": 0, "num_boost_round": 100,
                },
            },
        },
        "root_cause": {
            "dbscan": {"eps": 20, "min_samples": 3},
            "decision_tree": {"max_depth": 8, "min_samples_split": 5, "min_samples_leaf": 2, "random_state": 42},
        },
        "redis": {
            "url": "redis://localhost:6379", "stream_max_len": 100000,
            "consumer_group": "wafer-system",
            "consumer_names": {"yield_predictor": "yield-predictor-1", "root_cause_analyzer": "root-cause-1", "alarm_aggregator": "alarm-agg-1"},
        },
        "streams": {
            "defects_raw": "wafer.defects.raw",
            "yield_predictions": "wafer.yield.predicted",
            "root_cause_results": "wafer.root_cause.analyzed",
        },
        "alarm": {"wechat_aggregate_interval_seconds": 300, "max_messages_per_push": 20},
        "mqtt": {
            "broker_host": "localhost", "broker_port": 1883,
            "topic": "wafer/aoi/defects/#", "queue_maxsize": 100000,
            "worker_count": 8, "batch_size": 500, "batch_flush_interval": 2.0,
        },
    }
