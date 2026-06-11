import logging
import numpy as np
from typing import Optional, List

logger = logging.getLogger(__name__)


class ONNXEngine:
    def __init__(self, model_path: str, image_size: int = 224):
        self._model_path = model_path
        self._image_size = image_size
        self._session = None
        self._input_name = None
        self._output_name = None
        self._load()

    def _load(self):
        try:
            import onnxruntime as ort
            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            self._session = ort.InferenceSession(self._model_path, sess_options, providers=providers)
            input_info = self._session.get_inputs()[0]
            self._input_name = input_info.name
            self._output_name = self._session.get_outputs()[0].name
            logger.info(f"ONNX model loaded: {self._model_path}, providers={self._session.get_providers()}")
        except ImportError:
            logger.info("onnxruntime not installed, ONNX inference unavailable")
        except Exception as e:
            logger.warning(f"ONNX model load failed: {e}")

    def is_ready(self) -> bool:
        return self._session is not None

    def predict(self, pil_image, class_labels: List[str]) -> Optional[dict]:
        if self._session is None:
            return None
        try:
            from PIL import Image
            img = pil_image.resize((self._image_size, self._image_size))
            img_array = np.array(img).astype(np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            img_array = (img_array - mean) / std
            img_array = np.transpose(img_array, (2, 0, 1))
            img_array = np.expand_dims(img_array, axis=0).astype(np.float32)
            outputs = self._session.run([self._output_name], {self._input_name: img_array})
            logits = outputs[0][0]
            exp_logits = np.exp(logits - np.max(logits))
            probabilities = exp_logits / exp_logits.sum()
            pred_idx = int(np.argmax(probabilities))
            confidence = float(probabilities[pred_idx])
            all_probs = {class_labels[i]: round(float(probabilities[i]), 4)
                         for i in range(min(len(class_labels), len(probabilities)))}
            predicted_type = class_labels[pred_idx] if pred_idx < len(class_labels) else "unknown"
            return {
                "predicted_type": predicted_type,
                "confidence": round(confidence, 4),
                "all_probabilities": all_probs,
                "model_name": "cnn_onnx",
            }
        except Exception as e:
            logger.warning(f"ONNX predict failed: {e}")
            return None

    def get_stats(self) -> dict:
        return {
            "engine": "onnx_runtime",
            "model_path": self._model_path,
            "ready": self.is_ready(),
            "providers": self._session.get_providers() if self._session else [],
        }
