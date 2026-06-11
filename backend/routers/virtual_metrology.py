from fastapi import APIRouter, HTTPException, Query
from datetime import datetime
from models import (
    VirtualMetrologyRequest, VirtualMetrologyResponse, SPCChartResponse,
    ConceptDriftResponse, DriftInfoResponse, MLflowModelVersionsResponse,
    MLflowRegisterResponse,
)
from modules.virtual_metrology import virtual_metrology_module

router = APIRouter()


@router.post("/predict", response_model=VirtualMetrologyResponse)
async def predict_virtual_metrology(request: VirtualMetrologyRequest):
    result = await virtual_metrology_module.predict(request.wafer_id, request.step_id)
    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])
    return VirtualMetrologyResponse(
        wafer_id=result["wafer_id"],
        step_id=result["step_id"],
        predicted_film_thickness=result.get("predicted_film_thickness"),
        predicted_cd=result.get("predicted_cd"),
        actual_film_thickness=result.get("actual_film_thickness"),
        actual_cd=result.get("actual_cd"),
        model_used=result.get("model_used"),
        confidence=result.get("confidence"),
        sensor_features=result.get("sensor_features"),
        timestamp=result["timestamp"],
    )


@router.get("/spc-chart/{step_id}", response_model=SPCChartResponse)
async def get_spc_chart(
    step_id: str,
    metric: str = Query("film_thickness", regex="^(film_thickness|critical_dimension)$"),
    hours: int = Query(72, ge=1, le=720),
):
    result = await virtual_metrology_module.get_spc_chart(step_id, metric, hours)
    return SPCChartResponse(**result)


@router.get("/drift-detect", response_model=ConceptDriftResponse)
async def detect_concept_drift():
    result = virtual_metrology_module.detect_concept_drift()
    return ConceptDriftResponse(**result)


@router.get("/drift-info", response_model=DriftInfoResponse)
async def get_drift_info():
    return DriftInfoResponse(**virtual_metrology_module.get_drift_info())


@router.get("/model-versions", response_model=MLflowModelVersionsResponse)
async def get_model_versions():
    return MLflowModelVersionsResponse(**virtual_metrology_module.get_model_versions())


@router.post("/register-model", response_model=MLflowRegisterResponse)
async def register_model(model_name: str = "vm_film_thickness"):
    result = virtual_metrology_module.register_current_model(model_name)
    return MLflowRegisterResponse(**result)


@router.get("/history/{wafer_id}")
async def get_vm_history(wafer_id: str, limit: int = 20):
    from services.data_store import DataStore
    if DataStore.is_db():
        from database import db
        cursor = db.virtual_metrology.find({"wafer_id": wafer_id}).sort("timestamp", -1).limit(limit)
        results = await cursor.to_list(limit)
        for r in results:
            r.pop("_id", None)
        return results
    return []


@router.get("/stats")
async def get_vm_stats():
    return virtual_metrology_module.get_stats()
