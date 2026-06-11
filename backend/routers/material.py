from fastapi import APIRouter, HTTPException
from datetime import datetime
from models import (
    MaterialBatchCreate, MaterialBatchResponse,
    MaterialBindingRequest, TraceabilityAnalysisRequest,
    TraceabilityAnalysisResponse, CorrelationTestResult,
    TraceChainResponse,
)
from modules.material_tracer import material_trace_module

router = APIRouter()


@router.post("/batches", response_model=MaterialBatchResponse)
async def create_material_batch(batch: MaterialBatchCreate):
    result = await material_trace_module.register_material(
        material_type=batch.material_type,
        batch_id=batch.batch_id,
        supplier=batch.supplier,
        received_date=batch.received_date,
        expiry_date=batch.expiry_date,
        properties=batch.properties,
    )
    if "error" in result:
        raise HTTPException(status_code=400, detail=result["error"])
    return MaterialBatchResponse(**result)


@router.get("/batches")
async def list_material_batches(material_type: str = None, limit: int = 50):
    from services.data_store import DataStore
    if DataStore.is_db():
        from database import db
        query = {}
        if material_type:
            query["material_type"] = material_type
        cursor = db.material_batches.find(query).sort("created_at", -1).limit(limit)
        results = await cursor.to_list(limit)
        for r in results:
            r.pop("_id", None)
        return results
    return []


@router.post("/bind")
async def bind_material(request: MaterialBindingRequest):
    result = await material_trace_module.bind_material(
        wafer_id=request.wafer_id,
        material_type=request.material_type,
        material_batch_id=request.material_batch_id,
    )
    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])
    return result


@router.get("/wafer/{wafer_id}")
async def get_wafer_materials(wafer_id: str):
    return await material_trace_module.get_wafer_materials(wafer_id)


@router.get("/trace-chain/{wafer_id}", response_model=TraceChainResponse)
async def get_trace_chain(wafer_id: str):
    result = await material_trace_module.get_trace_chain(wafer_id)
    return TraceChainResponse(**result)


@router.post("/analyze", response_model=TraceabilityAnalysisResponse)
async def analyze_traceability(request: TraceabilityAnalysisRequest):
    result = await material_trace_module.analyze(
        wafer_ids=request.wafer_ids,
        batch_id=request.batch_id,
        time_window_hours=request.time_window_hours,
    )
    return TraceabilityAnalysisResponse(
        suspicious_materials=[
            CorrelationTestResult(**sm) for sm in result["suspicious_materials"]
        ],
        analysis_summary=result["analysis_summary"],
        timestamp=result["timestamp"],
    )


@router.post("/demo-bindings")
async def generate_demo_bindings():
    count = await material_trace_module.generate_demo_bindings()
    return {"generated_bindings": count}


@router.get("/stats")
async def get_material_stats():
    return material_trace_module.get_stats()
