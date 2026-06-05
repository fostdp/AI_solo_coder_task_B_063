from fastapi import APIRouter, HTTPException
from datetime import datetime
from services.data_store import DataStore
from models import YieldPredictionRequest, YieldPredictionResponse
from modules.yield_predictor import yield_predictor_module
from modules.alarm_aggregator import alarm_aggregator

router = APIRouter()


@router.post("/predict", response_model=YieldPredictionResponse)
async def predict_yield(request: YieldPredictionRequest):
    result = await yield_predictor_module.predict_and_store(request.wafer_id)

    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])

    is_risk = result["predicted_yield"] < 90.0

    if result["predicted_yield"] < 85.0:
        wafer = await DataStore.find_one_wafer({"wafer_id": request.wafer_id})
        await alarm_aggregator.create_batch_alert(
            wafer_id=request.wafer_id,
            batch_id=wafer.get("batch_id", "") if wafer else "",
            predicted_yield=result["predicted_yield"],
        )

    return YieldPredictionResponse(
        wafer_id=request.wafer_id,
        predicted_yield=result["predicted_yield"],
        is_risk=is_risk,
        feature_importance=result.get("feature_importance"),
        model_used=result.get("model_used"),
        imputed_features=result.get("imputed_features"),
        timestamp=datetime.utcnow(),
    )


@router.get("/history/{wafer_id}")
async def get_yield_history(wafer_id: str, limit: int = 10):
    import json
    from fastapi.responses import JSONResponse
    predictions = await DataStore.find_yield_predictions(
        {"wafer_id": wafer_id}, sort=[("timestamp", -1)], limit=limit
    )
    for p in predictions:
        p.pop("_id", None)
    return JSONResponse(content=json.loads(json.dumps(predictions, default=str)))


@router.get("/risk-batches")
async def get_risk_batches():
    wafers = await DataStore.find_wafers({"status": "risk"})
    for w in wafers:
        w.pop("_id", None)
    return wafers
