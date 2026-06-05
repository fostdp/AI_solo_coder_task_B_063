from fastapi import APIRouter, HTTPException
from datetime import datetime, timedelta
from models import RootCauseRequest, RootCauseResponse
from modules.root_cause_analyzer import root_cause_analyzer_module

router = APIRouter()


@router.post("/analyze", response_model=RootCauseResponse)
async def analyze_root_cause(request: RootCauseRequest):
    result = await root_cause_analyzer_module.analyze_and_store(
        request.step_id, request.time_window_hours
    )

    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])

    return RootCauseResponse(
        step_id=request.step_id,
        pattern_type=result.get("pattern_type", "none"),
        root_equipment=result.get("root_equipment"),
        root_params=result.get("root_params"),
        confidence=result.get("confidence", 0.0),
        details=result.get("details"),
        timestamp=datetime.utcnow(),
    )


@router.get("/history/{step_id}")
async def get_root_cause_history(step_id: str, limit: int = 10):
    from services.data_store import DataStore
    analyses = await DataStore.find_root_causes(
        {"step_id": step_id}, sort=[("timestamp", -1)], limit=limit
    )
    for a in analyses:
        a.pop("_id", None)
    return analyses
