from fastapi import APIRouter, HTTPException, Query
from datetime import datetime
from models import HotspotDetectionRequest, HotspotDetectionResponse, HotspotRegion, LayoutStatsResponse
from modules.hotspot_detector import hotspot_detector_module

router = APIRouter()


@router.post("/detect", response_model=HotspotDetectionResponse)
async def detect_hotspots(request: HotspotDetectionRequest):
    result = await hotspot_detector_module.detect(request.wafer_id, request.design_layout_id)
    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])
    return HotspotDetectionResponse(
        wafer_id=result["wafer_id"],
        hotspot_regions=[
            HotspotRegion(**hr) for hr in result["hotspot_regions"]
        ],
        total_hotspots=result["total_hotspots"],
        high_risk_count=result["high_risk_count"],
        model_used=result.get("model_used"),
        timestamp=result["timestamp"],
    )


@router.get("/layout-stats", response_model=LayoutStatsResponse)
async def get_layout_stats():
    return LayoutStatsResponse(**hotspot_detector_module.get_layout_stats())


@router.get("/history/{wafer_id}")
async def get_hotspot_history(wafer_id: str, limit: int = 10):
    from services.data_store import DataStore
    if DataStore.is_db():
        from database import db
        cursor = db.hotspot_detections.find({"wafer_id": wafer_id}).sort("timestamp", -1).limit(limit)
        results = await cursor.to_list(limit)
        for r in results:
            r.pop("_id", None)
        return results
    return []


@router.get("/stats")
async def get_hotspot_stats():
    return hotspot_detector_module.get_stats()
