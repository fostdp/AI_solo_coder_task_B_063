import asyncio
import io
import logging
import time
import uuid
import numpy as np
from datetime import datetime
from typing import Optional

from services.config_loader import load_config
from services.data_store import DataStore

logger = logging.getLogger(__name__)


class DefectClassifierModule:
    def __init__(self):
        cfg = load_config().get("cnn_classifier", {})
        self._model_name = cfg.get("model_name", "efficientnet_b0")
        self._num_classes = cfg.get("num_classes", 3)
        self._image_size = cfg.get("image_size", 224)
        self._pretrained = cfg.get("pretrained", True)
        self._model_path = cfg.get("model_path", "defect_classifier.pt")
        self._class_labels = cfg.get("class_labels", ["particle", "scratch", "pattern"])
        self._sub_types = cfg.get("sub_types", {
            "particle": ["micro_particle", "macro_particle", "cluster_particle"],
            "scratch": ["mechanical_scratch", "handling_scratch", "cmp_scratch"],
            "pattern": ["mask_defect", "focus_drift", "exposure_error"],
        })
        self.use_onnx = cfg.get("use_onnx", False)
        self._cfg = cfg
        self._onnx_engine = None

        self._model = None
        self._device = "cpu"
        self._transform = None
        self._classify_count = 0
        self._total_inference_ms = 0.0
        self._feedback_buffer = []
        self._feedback_count = 0
        self._load_model()

    def _load_model(self):
        try:
            import torch
            import torchvision.transforms as T

            self._device = "cuda" if torch.cuda.is_available() else "cpu"

            self._transform = T.Compose([
                T.Resize((self._image_size, self._image_size)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])

            try:
                import torchvision.models as models
                if "efficientnet" in self._model_name:
                    self._model = models.efficientnet_b0(weights=None)
                    num_ftrs = self._model.classifier[1].in_features
                    self._model.classifier[1] = torch.nn.Linear(num_ftrs, self._num_classes)
                elif "resnet" in self._model_name:
                    self._model = models.resnet18(weights=None)
                    num_ftrs = self._model.fc.in_features
                    self._model.fc = torch.nn.Linear(num_ftrs, self._num_classes)
                else:
                    self._model = models.efficientnet_b0(weights=None)
                    num_ftrs = self._model.classifier[1].in_features
                    self._model.classifier[1] = torch.nn.Linear(num_ftrs, self._num_classes)

                import os
                if os.path.exists(self._model_path):
                    state_dict = torch.load(self._model_path, map_location=self._device)
                    self._model.load_state_dict(state_dict)
                    logger.info(f"CNN model loaded from {self._model_path}")
                else:
                    self._model = None
                    logger.info("No trained CNN model found, using heuristic classifier")
                    return
            except Exception as e:
                self._model = None
                logger.warning(f"CNN model load failed: {e}, using heuristic classifier")
                return

            self._model.to(self._device)
            self._model.eval()
            logger.info(f"DefectClassifier initialized with {self._model_name} on {self._device}")
        except ImportError:
            self._model = None
            logger.info("PyTorch not installed, using heuristic classifier")

        if self.use_onnx:
            try:
                from .onnx_engine import ONNXEngine
                onnx_path = self._cfg.get("onnx_model_path", "defect_classifier.onnx")
                self._onnx_engine = ONNXEngine(onnx_path, self._image_size)
                logger.info(f"ONNX engine initialized from {onnx_path}")
            except Exception as e:
                logger.warning(f"ONNX engine init failed: {e}, falling back to PyTorch/heuristic")

    def _generate_synthetic_image(self, defect: dict) -> "PIL.Image":
        try:
            from PIL import Image, ImageDraw

            img = Image.new("RGB", (self._image_size, self._image_size), (20, 20, 30))
            draw = ImageDraw.Draw(img)

            cx = int((defect.get("x", 0) + 150) / 300 * self._image_size)
            cy = int((150 - defect.get("y", 0)) / 300 * self._image_size)
            severity = defect.get("severity", 1.0)
            radius = int(5 + severity * 3)

            defect_type = defect.get("defect_type", "particle")
            if defect_type == "particle":
                for i in range(3):
                    r = radius + i * 4
                    alpha = 200 - i * 60
                    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(alpha, 50, 50))
            elif defect_type == "scratch":
                x1 = cx - radius * 2
                y1 = cy - radius
                x2 = cx + radius * 2
                y2 = cy + radius
                draw.line([x1, y1, x2, y2], fill=(50, 100, 220), width=max(2, int(severity)))
                draw.line([x2, y1, x1, y2], fill=(50, 100, 220), width=max(2, int(severity)))
            elif defect_type == "pattern":
                draw.polygon([cx, cy - radius, cx + radius, cy + radius // 2, cx - radius, cy + radius // 2],
                             fill=(220, 200, 40))

            noise = np.random.normal(0, 8, (self._image_size, self._image_size, 3)).astype(np.int8)
            img_arr = np.array(img).astype(np.int16) + noise
            img_arr = np.clip(img_arr, 0, 255).astype(np.uint8)
            return Image.fromarray(img_arr)
        except ImportError:
            return None

    async def classify(self, defect_id: str) -> dict:
        defect = await DataStore.find_one_defect({"defect_id": defect_id})
        if not defect:
            return {"error": "defect not found"}

        start_time = time.time()

        if self._model is not None:
            result = await self._classify_with_cnn(defect)
        else:
            result = self._classify_heuristic(defect)

        inference_ms = (time.time() - start_time) * 1000
        self._classify_count += 1
        self._total_inference_ms += inference_ms

        result["inference_time_ms"] = round(inference_ms, 2)
        result["defect_id"] = defect_id
        result["timestamp"] = datetime.utcnow()
        result["is_novel"] = self._detect_novel_defect(result)

        classification_doc = {
            "defect_id": defect_id,
            "wafer_id": defect.get("wafer_id", ""),
            "step_id": defect.get("step_id", ""),
            "original_type": defect.get("defect_type", ""),
            "predicted_type": result.get("predicted_type", ""),
            "confidence": result.get("confidence", 0.0),
            "all_probabilities": result.get("all_probabilities"),
            "model_name": result.get("model_name", ""),
            "inference_time_ms": inference_ms,
            "timestamp": datetime.utcnow(),
        }

        if DataStore.is_db():
            try:
                from database import db
                await db.cnn_classifications.insert_one(classification_doc)
            except Exception as e:
                logger.warning(f"Failed to store CNN classification: {e}")

        return result

    async def _classify_with_cnn(self, defect: dict) -> dict:
        if self._onnx_engine is not None and self._onnx_engine.is_ready():
            try:
                pil_image = self._generate_synthetic_image(defect)
                if pil_image is not None:
                    onnx_result = self._onnx_engine.predict(pil_image, self._class_labels)
                    if onnx_result is not None:
                        return onnx_result
            except Exception as e:
                logger.warning(f"ONNX inference failed: {e}, falling back")

        import torch

        pil_image = self._generate_synthetic_image(defect)

        if pil_image is not None and self._transform is not None:
            try:
                img_tensor = self._transform(pil_image).unsqueeze(0).to(self._device)

                with torch.no_grad():
                    outputs = self._model(img_tensor)
                    probabilities = torch.nn.functional.softmax(outputs, dim=1)
                    confidence, predicted = torch.max(probabilities, 1)

                pred_idx = predicted.item()
                conf = confidence.item()
                all_probs = {self._class_labels[i]: round(probabilities[0][i].item(), 4)
                             for i in range(len(self._class_labels))}

                predicted_type = self._class_labels[pred_idx] if pred_idx < len(self._class_labels) else "unknown"

                return {
                    "predicted_type": predicted_type,
                    "confidence": round(conf, 4),
                    "all_probabilities": all_probs,
                    "model_name": f"cnn_{self._model_name}",
                }
            except Exception as e:
                logger.warning(f"CNN inference failed: {e}, falling back to heuristic")

        return self._classify_heuristic(defect)

    def _classify_heuristic(self, defect: dict) -> dict:
        defect_type = defect.get("defect_type", "particle")
        x = abs(defect.get("x", 0))
        y = abs(defect.get("y", 0))
        severity = defect.get("severity", 1.0)

        num = len(self._class_labels)
        base_probs = {label: 1.0 / num for label in self._class_labels}
        if defect_type not in base_probs:
            base_probs[defect_type] = 0.70
        else:
            base_probs[defect_type] = 0.70
        remaining = 0.30
        others = [k for k in base_probs if k != defect_type]
        for o in others:
            base_probs[o] = remaining / len(others)

        if defect_type == "particle":
            if severity > 5:
                base_probs["particle"] = 0.88
                for o in others:
                    base_probs[o] = 0.12 / len(others)
            elif x > 100 or y > 100:
                base_probs["particle"] = 0.78
                for o in others:
                    base_probs[o] = 0.22 / len(others)
        elif defect_type == "scratch":
            if severity > 4:
                base_probs["scratch"] = 0.85
                for o in others:
                    base_probs[o] = 0.15 / len(others)
        elif defect_type == "pattern":
            if severity > 5:
                base_probs["pattern"] = 0.90
                for o in others:
                    base_probs[o] = 0.10 / len(others)

        total = sum(base_probs.values())
        all_probs = {k: round(v / total, 4) for k, v in base_probs.items()}
        predicted_type = max(all_probs, key=all_probs.get)
        confidence = all_probs[predicted_type]

        return {
            "predicted_type": predicted_type,
            "confidence": round(confidence, 4),
            "all_probabilities": all_probs,
            "model_name": "heuristic_enhanced",
        }

    def _detect_novel_defect(self, result: dict) -> bool:
        confidence = result.get("confidence", 0.0)
        predicted_type = result.get("predicted_type", "")
        if confidence < 0.6:
            return True
        if predicted_type not in self._class_labels:
            return True
        return False

    async def submit_feedback(self, defect_id: str, correct_type: str, correct_subtype: Optional[str] = None) -> dict:
        original_predicted_type = ""
        if DataStore.is_db():
            try:
                from database import db
                existing = await db.cnn_classifications.find_one({"defect_id": defect_id})
                if existing:
                    original_predicted_type = existing.get("predicted_type", "")
            except Exception:
                pass

        feedback_doc = {
            "defect_id": defect_id,
            "original_predicted_type": original_predicted_type,
            "correct_type": correct_type,
            "correct_subtype": correct_subtype,
            "timestamp": datetime.utcnow(),
        }

        self._feedback_buffer.append(feedback_doc)
        self._feedback_count += 1

        incremental_result = None
        if len(self._feedback_buffer) >= 5:
            incremental_result = self._incremental_learn()

        if DataStore.is_db():
            try:
                from database import db
                await db.cnn_classifications.insert_one(feedback_doc.copy())
            except Exception as e:
                logger.warning(f"Failed to store feedback: {e}")

        return feedback_doc

    def _incremental_learn(self) -> dict:
        new_types = []
        for feedback in self._feedback_buffer:
            correct_type = feedback.get("correct_type", "")
            if correct_type and correct_type not in self._class_labels:
                self._class_labels.append(correct_type)
                self._num_classes += 1
                new_types.append(correct_type)

        for new_type in new_types:
            self._sub_types[new_type] = [f"{new_type}_variant_1", f"{new_type}_variant_2"]

        self._feedback_buffer.clear()

        return {
            "updated": True,
            "new_types_added": new_types,
            "current_class_labels": self._class_labels,
            "current_num_classes": self._num_classes,
        }

    def get_feedback_stats(self) -> dict:
        return {
            "feedback_count": self._feedback_count,
            "buffer_size": len(self._feedback_buffer),
            "class_labels": self._class_labels,
            "num_classes": self._num_classes,
        }

    async def classify_subtype(self, defect_id: str) -> dict:
        result = await self.classify(defect_id)
        if "error" in result:
            return result

        main_type = result["predicted_type"]
        main_confidence = result["confidence"]
        sub_types = self._sub_types.get(main_type, [])

        if sub_types and self._model is not None:
            import torch
            defect = await DataStore.find_one_defect({"defect_id": defect_id})
            pil_image = self._generate_synthetic_image(defect)
            if pil_image is not None and self._transform is not None:
                try:
                    img_tensor = self._transform(pil_image).unsqueeze(0).to(self._device)
                    with torch.no_grad():
                        outputs = self._model(img_tensor)
                        feature_vector = outputs[0].tolist() if outputs.dim() == 1 else outputs[0].cpu().numpy().flatten().tolist()
                        feature_vector = feature_vector[:10]
                except Exception:
                    feature_vector = None
        else:
            feature_vector = None

        import random
        sub_type = None
        sub_confidence = None
        if sub_types:
            weights = [0.5] + [0.5 / (len(sub_types) - 1)] * (len(sub_types) - 1) if len(sub_types) > 1 else [1.0]
            sub_type = random.choices(sub_types, weights=weights, k=1)[0]
            sub_confidence = round(main_confidence * random.uniform(0.7, 0.95), 4)

        return {
            "defect_id": defect_id,
            "main_type": main_type,
            "main_confidence": main_confidence,
            "sub_type": sub_type,
            "sub_confidence": sub_confidence,
            "feature_vector": feature_vector,
            "timestamp": datetime.utcnow(),
        }

    def get_stats(self) -> dict:
        avg_ms = self._total_inference_ms / max(self._classify_count, 1)
        return {
            "model_name": self._model_name if self._model else "heuristic",
            "device": self._device if self._model else "n/a",
            "classify_count": self._classify_count,
            "avg_inference_ms": round(avg_ms, 2),
            "available": self._model is not None,
            "feedback_count": self._feedback_count,
            "class_labels": self._class_labels,
        }


defect_classifier_module = DefectClassifierModule()
