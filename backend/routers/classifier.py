from fastapi import APIRouter, HTTPException
from datetime import datetime
from models import (
    CNNClassificationRequest, CNNClassificationResponse, CNNSubtypeResponse,
    ClassificationFeedbackRequest, ClassificationFeedbackResponse,
    IncrementalLearnResponse, FeedbackStatsResponse, ONNXInferenceStats,
)
from modules.defect_classifier import defect_classifier_module

router = APIRouter()


@router.post("/classify", response_model=CNNClassificationResponse)
async def classify_defect(request: CNNClassificationRequest):
    result = await defect_classifier_module.classify(request.defect_id)
    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])
    return CNNClassificationResponse(
        defect_id=result["defect_id"],
        predicted_type=result["predicted_type"],
        confidence=result["confidence"],
        all_probabilities=result.get("all_probabilities"),
        model_name=result.get("model_name"),
        inference_time_ms=result.get("inference_time_ms"),
        timestamp=result["timestamp"],
    )


@router.post("/classify-subtype", response_model=CNNSubtypeResponse)
async def classify_defect_subtype(request: CNNClassificationRequest):
    result = await defect_classifier_module.classify_subtype(request.defect_id)
    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])
    return CNNSubtypeResponse(
        defect_id=result["defect_id"],
        main_type=result["main_type"],
        main_confidence=result["main_confidence"],
        sub_type=result.get("sub_type"),
        sub_confidence=result.get("sub_confidence"),
        feature_vector=result.get("feature_vector"),
        timestamp=result["timestamp"],
    )


@router.post("/feedback", response_model=ClassificationFeedbackResponse)
async def submit_classification_feedback(request: ClassificationFeedbackRequest):
    result = await defect_classifier_module.submit_feedback(
        defect_id=request.defect_id,
        correct_type=request.correct_type,
        correct_subtype=request.correct_subtype,
    )
    return ClassificationFeedbackResponse(
        defect_id=result["defect_id"],
        original_predicted_type=result.get("original_predicted_type"),
        correct_type=result["correct_type"],
        correct_subtype=result.get("correct_subtype"),
        timestamp=result["timestamp"],
    )


@router.post("/incremental-learn", response_model=IncrementalLearnResponse)
async def trigger_incremental_learn():
    result = defect_classifier_module._incremental_learn()
    return IncrementalLearnResponse(**result)


@router.get("/feedback-stats", response_model=FeedbackStatsResponse)
async def get_feedback_stats():
    return FeedbackStatsResponse(**defect_classifier_module.get_feedback_stats())


@router.get("/onnx-stats", response_model=ONNXInferenceStats)
async def get_onnx_stats():
    if defect_classifier_module._onnx_engine is not None:
        return ONNXInferenceStats(**defect_classifier_module._onnx_engine.get_stats())
    return ONNXInferenceStats(engine="onnx_runtime", model_path="", ready=False, providers=[])


@router.get("/history/{defect_id}")
async def get_classification_history(defect_id: str, limit: int = 10):
    from services.data_store import DataStore
    if not defect_classifier_module._model and not DataStore.is_db():
        return []
    from database import db
    if DataStore.is_db():
        cursor = db.cnn_classifications.find({"defect_id": defect_id}).sort("timestamp", -1).limit(limit)
        results = await cursor.to_list(limit)
        for r in results:
            r.pop("_id", None)
        return results
    return []


@router.get("/stats")
async def get_classifier_stats():
    return defect_classifier_module.get_stats()
