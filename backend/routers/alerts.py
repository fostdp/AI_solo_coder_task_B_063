from fastapi import APIRouter, HTTPException, Query
from datetime import datetime
from typing import Optional
from services.data_store import DataStore
from models import AlertCreate, AlertResponse, AlertLevel, AlertStatus
from modules.alarm_aggregator import alarm_aggregator
import uuid

router = APIRouter()


@router.get("/", response_model=list[AlertResponse])
async def get_alerts(
    level: Optional[int] = Query(None),
    status: Optional[str] = Query(None),
    limit: int = Query(50, le=200),
):
    query = {}
    if level is not None:
        query["level"] = level
    if status:
        query["status"] = status

    alerts = await DataStore.find_alerts(query, sort=[("timestamp", -1)], limit=limit)
    result = []
    for a in alerts:
        a.pop("_id", None)
        result.append(AlertResponse(**a))
    return result


@router.post("/", response_model=AlertResponse)
async def create_alert(alert: AlertCreate):
    alert_id = f"ALT-{uuid.uuid4().hex[:8].upper()}"
    doc = {
        "alert_id": alert_id,
        "level": alert.level.value,
        "message": alert.message,
        "wafer_id": alert.wafer_id,
        "step_id": alert.step_id,
        "batch_id": alert.batch_id,
        "status": "active",
        "timestamp": datetime.utcnow(),
    }

    await DataStore.insert_alert(doc)

    return AlertResponse(
        alert_id=alert_id,
        level=alert.level,
        message=alert.message,
        wafer_id=alert.wafer_id,
        step_id=alert.step_id,
        batch_id=alert.batch_id,
        status=AlertStatus.ACTIVE,
        timestamp=doc["timestamp"],
    )


@router.put("/{alert_id}/acknowledge")
async def acknowledge_alert(alert_id: str):
    await DataStore.update_alert(alert_id, {"status": "acknowledged"})
    return {"alert_id": alert_id, "status": "acknowledged"}


@router.put("/{alert_id}/resolve")
async def resolve_alert(alert_id: str):
    await DataStore.update_alert(alert_id, {"status": "resolved"})
    return {"alert_id": alert_id, "status": "resolved"}


@router.get("/stats")
async def get_alert_stats():
    results = await DataStore.aggregate_alerts([])

    result = {}
    for s in results:
        level = s["_id"]["level"]
        status = s["_id"]["status"]
        key = f"level_{level}_{status}"
        result[key] = s["count"]

    return result
