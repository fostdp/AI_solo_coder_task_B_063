from fastapi import APIRouter, HTTPException
from datetime import datetime, timedelta
from services.data_store import DataStore
from models import RootCauseRequest, RootCauseResponse
from services.root_cause_model import RootCauseAnalyzer

router = APIRouter()
analyzer = RootCauseAnalyzer()


@router.post("/analyze", response_model=RootCauseResponse)
async def analyze_root_cause(request: RootCauseRequest):
    step_info = await DataStore.find_one_process_step({"step_id": request.step_id})
    if not step_info:
        raise HTTPException(status_code=404, detail="Process step not found")

    since = datetime.utcnow() - timedelta(hours=request.time_window_hours)
    defects = await DataStore.find_defects(
        {"step_id": request.step_id, "timestamp": {"$gte": since}},
        limit=50000,
    )

    if not defects:
        return RootCauseResponse(
            step_id=request.step_id,
            pattern_type="none",
            root_equipment=None,
            root_params=None,
            confidence=0.0,
            details={"message": "No defects found in time window"},
            timestamp=datetime.utcnow(),
        )

    result = analyzer.analyze(defects, step_info)

    analysis_doc = {
        "step_id": request.step_id,
        "pattern_type": result["pattern_type"],
        "root_equipment": result.get("root_equipment"),
        "root_params": result.get("root_params"),
        "confidence": result["confidence"],
        "details": result.get("details"),
        "timestamp": datetime.utcnow(),
    }
    await DataStore.insert_root_cause(analysis_doc)

    return RootCauseResponse(
        step_id=request.step_id,
        pattern_type=result["pattern_type"],
        root_equipment=result.get("root_equipment"),
        root_params=result.get("root_params"),
        confidence=result["confidence"],
        details=result.get("details"),
        timestamp=analysis_doc["timestamp"],
    )


@router.get("/history/{step_id}")
async def get_root_cause_history(step_id: str, limit: int = 10):
    analyses = await DataStore.find_root_causes(
        {"step_id": step_id}, sort=[("timestamp", -1)], limit=limit
    )
    for a in analyses:
        a.pop("_id", None)
    return analyses
