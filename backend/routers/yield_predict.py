from fastapi import APIRouter, HTTPException
from datetime import datetime
from services.data_store import DataStore
from models import YieldPredictionRequest, YieldPredictionResponse
from services.yield_model import YieldPredictor

router = APIRouter()
predictor = YieldPredictor()


@router.post("/predict", response_model=YieldPredictionResponse)
async def predict_yield(request: YieldPredictionRequest):
    wafer = await DataStore.find_one_wafer({"wafer_id": request.wafer_id})
    if not wafer:
        raise HTTPException(status_code=404, detail="Wafer not found")

    defects = await DataStore.find_defects({"wafer_id": request.wafer_id}, limit=10000)

    result = predictor.predict(wafer, defects)

    is_risk = result["predicted_yield"] < 90.0

    prediction_doc = {
        "wafer_id": request.wafer_id,
        "predicted_yield": result["predicted_yield"],
        "is_risk": is_risk,
        "feature_importance": result.get("feature_importance"),
        "timestamp": datetime.utcnow(),
    }
    await DataStore.insert_yield_prediction(prediction_doc)

    if is_risk:
        status = "risk"
    else:
        status = wafer.get("status", "in_process")
    await DataStore.update_wafer(request.wafer_id, {
        "predicted_yield": result["predicted_yield"],
        "status": status,
        "updated_at": datetime.utcnow(),
    })

    if result["predicted_yield"] < 85.0:
        from services.alert_service import AlertService
        alert_svc = AlertService()
        await alert_svc.create_batch_alert(
            wafer_id=request.wafer_id,
            batch_id=wafer.get("batch_id", ""),
            predicted_yield=result["predicted_yield"],
        )

    return YieldPredictionResponse(
        wafer_id=request.wafer_id,
        predicted_yield=result["predicted_yield"],
        is_risk=is_risk,
        feature_importance=result.get("feature_importance"),
        model_used=result.get("model_used"),
        imputed_features=result.get("imputed_features"),
        timestamp=prediction_doc["timestamp"],
    )


@router.get("/history/{wafer_id}")
async def get_yield_history(wafer_id: str, limit: int = 10):
    predictions = await DataStore.find_yield_predictions(
        {"wafer_id": wafer_id}, sort=[("timestamp", -1)], limit=limit
    )
    for p in predictions:
        p.pop("_id", None)
    return predictions


@router.get("/risk-batches")
async def get_risk_batches():
    wafers = await DataStore.find_wafers({"status": "risk"})
    for w in wafers:
        w.pop("_id", None)
    return wafers
