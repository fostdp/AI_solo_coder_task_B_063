from fastapi import APIRouter, HTTPException, Query
from datetime import datetime
from typing import Optional
from services.data_store import DataStore
from models import DefectCreate, DefectResponse
import uuid

router = APIRouter()


@router.get("/wafer/list")
async def list_wafers():
    wafers = await DataStore.find_wafers(sort=[("wafer_id", 1)])
    for w in wafers:
        w.pop("_id", None)
    return wafers


@router.post("/wafer/init")
async def init_wafer(wafer: dict):
    existing = await DataStore.find_one_wafer({"wafer_id": wafer["wafer_id"]})
    if existing:
        return {"status": "exists", "wafer_id": wafer["wafer_id"]}

    doc = {
        "wafer_id": wafer["wafer_id"],
        "batch_id": wafer.get("batch_id", ""),
        "total_steps": wafer.get("total_steps", 200),
        "current_step": wafer.get("current_step", 0),
        "status": "in_process",
        "predicted_yield": None,
        "created_at": datetime.utcnow(),
        "updated_at": datetime.utcnow(),
    }
    await DataStore.insert_wafer(doc)
    return {"status": "created", "wafer_id": wafer["wafer_id"]}


@router.post("/", response_model=DefectResponse)
async def create_defect(defect: DefectCreate):
    defect_id = f"DEF-{uuid.uuid4().hex[:8].upper()}"
    timestamp = defect.timestamp or datetime.utcnow()

    doc = {
        "defect_id": defect_id,
        "wafer_id": defect.wafer_id,
        "step_id": defect.step_id,
        "defect_type": defect.defect_type.value,
        "x": defect.x,
        "y": defect.y,
        "severity": defect.severity,
        "timestamp": timestamp,
    }

    await DataStore.insert_defect(doc)

    return DefectResponse(
        defect_id=defect_id,
        wafer_id=defect.wafer_id,
        step_id=defect.step_id,
        defect_type=defect.defect_type,
        x=defect.x,
        y=defect.y,
        severity=defect.severity,
        timestamp=timestamp,
        sem_image_url=f"/api/defects/{defect_id}/sem-image",
        process_trace=[],
    )


@router.get("/wafer/{wafer_id}/defects", response_model=list[DefectResponse])
async def get_wafer_defects(
    wafer_id: str,
    step_id: Optional[str] = Query(None),
    defect_type: Optional[str] = Query(None),
    limit: int = Query(500, le=2000),
):
    query = {"wafer_id": wafer_id}
    if step_id:
        query["step_id"] = step_id
    if defect_type:
        query["defect_type"] = defect_type

    defects = await DataStore.find_defects(query, sort=[("timestamp", -1)], limit=limit)
    result = []
    for d in defects:
        d.pop("_id", None)
        result.append(DefectResponse(
            defect_id=d["defect_id"],
            wafer_id=d["wafer_id"],
            step_id=d["step_id"],
            defect_type=d["defect_type"],
            x=d["x"],
            y=d["y"],
            severity=d["severity"],
            timestamp=d["timestamp"],
            sem_image_url=f"/api/defects/{d['defect_id']}/sem-image",
            process_trace=[],
        ))
    return result


@router.get("/wafer/{wafer_id}/heatmap")
async def get_defect_heatmap(
    wafer_id: str,
    grid_size: int = Query(20, ge=5, le=50),
):
    defects = await DataStore.find_defects({"wafer_id": wafer_id}, limit=10000)
    if not defects:
        return {"wafer_id": wafer_id, "grid_size": grid_size, "heatmap": []}

    grid = [[0] * grid_size for _ in range(grid_size)]
    wafer_radius = 150.0
    cell_size = (2 * wafer_radius) / grid_size

    for d in defects:
        gx = int((d["x"] + wafer_radius) / cell_size)
        gy = int((d["y"] + wafer_radius) / cell_size)
        if 0 <= gx < grid_size and 0 <= gy < grid_size:
            grid[gy][gx] += 1

    max_val = max(max(row) for row in grid) or 1
    normalized = [[cell / max_val for cell in row] for row in grid]

    return {
        "wafer_id": wafer_id,
        "grid_size": grid_size,
        "heatmap": normalized,
        "max_defect_count": max_val,
        "total_defects": len(defects),
    }


@router.get("/wafer/{wafer_id}")
async def get_wafer_detail(wafer_id: str):
    dfts = await DataStore.find_defects({"wafer_id": wafer_id}, sort=[("timestamp", -1)], limit=500)
    result = []
    for d in dfts:
        d.pop("_id", None)
        result.append(d)
    return result


@router.get("/{defect_id}", response_model=DefectResponse)
async def get_defect(defect_id: str):
    d = await DataStore.find_one_defect({"defect_id": defect_id})
    if not d:
        raise HTTPException(status_code=404, detail="Defect not found")

    d.pop("_id", None)

    return DefectResponse(
        defect_id=d["defect_id"],
        wafer_id=d["wafer_id"],
        step_id=d["step_id"],
        defect_type=d["defect_type"],
        x=d["x"],
        y=d["y"],
        severity=d["severity"],
        timestamp=d["timestamp"],
        sem_image_url=f"/api/defects/{defect_id}/sem-image",
        process_trace=await _build_process_trace(d["wafer_id"]),
    )


@router.get("/{defect_id}/sem-image")
async def get_sem_image(defect_id: str):
    d = await DataStore.find_one_defect({"defect_id": defect_id})
    if not d:
        raise HTTPException(status_code=404, detail="Defect not found")

    return {
        "defect_id": defect_id,
        "defect_type": d["defect_type"],
        "sem_image_url": f"https://trae-api-cn.mchost.guru/api/ide/v1/text_to_image?prompt=SEM%20microscopy%20image%20of%20semiconductor%20wafer%20{d['defect_type']}%20defect%2C%20high%20magnification%2C%20grayscale%2C%20scientific%20imaging&image_size=square_hd",
        "coordinates": {"x": d["x"], "y": d["y"]},
        "severity": d["severity"],
    }


@router.post("/bulk")
async def create_defects_bulk(defects: list[dict]):
    docs = []
    for defect in defects:
        defect_id = f"DEF-{uuid.uuid4().hex[:8].upper()}"
        ts = defect.get("timestamp")
        if isinstance(ts, str):
            try:
                from dateutil.parser import parse as parse_dt
                timestamp = parse_dt(ts)
            except Exception:
                timestamp = datetime.utcnow()
        elif isinstance(ts, datetime):
            timestamp = ts
        else:
            timestamp = datetime.utcnow()

        docs.append({
            "defect_id": defect_id,
            "wafer_id": defect.get("wafer_id", ""),
            "step_id": defect.get("step_id", ""),
            "defect_type": defect.get("defect_type", "particle"),
            "x": defect.get("x", 0),
            "y": defect.get("y", 0),
            "severity": defect.get("severity", 1.0),
            "timestamp": timestamp,
        })

    if docs:
        await DataStore.insert_defects(docs)

    return {"inserted_count": len(docs)}


async def _build_process_trace(wafer_id: str):
    wafer = await DataStore.find_one_wafer({"wafer_id": wafer_id})
    if not wafer:
        return []

    defects = await DataStore.find_defects({"wafer_id": wafer_id}, sort=[("timestamp", 1)], limit=1000)

    step_defects = {}
    for d in defects:
        sid = d["step_id"]
        if sid not in step_defects:
            step_defects[sid] = {"particle": 0, "scratch": 0, "pattern": 0}
        dtype = d.get("defect_type", "particle")
        if dtype in step_defects[sid]:
            step_defects[sid][dtype] += 1

    step_info = await DataStore.find_process_steps()
    step_map = {s["step_id"]: s for s in step_info}

    trace = []
    for sid, counts in step_defects.items():
        info = step_map.get(sid, {})
        trace.append({
            "step_id": sid,
            "step_name": info.get("step_name", sid),
            "equipment_id": info.get("equipment_id", "UNKNOWN"),
            "defect_counts": counts,
            "total_defects": sum(counts.values()),
        })

    return trace
