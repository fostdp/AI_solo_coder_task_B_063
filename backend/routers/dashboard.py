from fastapi import APIRouter, Query
from datetime import datetime, timedelta
from collections import Counter
from services.data_store import DataStore
from models import DefectStat, StepYieldRanking, EquipmentAnomalyRanking

router = APIRouter()


@router.get("/defect-trend", response_model=list[DefectStat])
async def get_defect_trend(days: int = Query(30, ge=1, le=90)):
    since = datetime.utcnow() - timedelta(days=days)

    results = await DataStore.aggregate_defects([
        {"$match": {"timestamp": {"$gte": since}}},
        {
            "$group": {
                "_id": {
                    "date": {"$dateToString": {"format": "%Y-%m-%d", "date": "$timestamp"}},
                    "defect_type": "$defect_type",
                },
                "count": {"$sum": 1},
            }
        },
    ])

    date_map = {}
    for r in results:
        date_str = r["_id"]["date"]
        dtype = r["_id"]["defect_type"]
        count = r["count"]

        if date_str not in date_map:
            date_map[date_str] = {"date": date_str, "particle": 0, "scratch": 0, "pattern": 0}
        date_map[date_str][dtype] = count

    trend = []
    for date_str in sorted(date_map.keys()):
        d = date_map[date_str]
        trend.append(DefectStat(
            date=d["date"],
            total_defects=d["particle"] + d["scratch"] + d["pattern"],
            particle_count=d["particle"],
            scratch_count=d["scratch"],
            pattern_count=d["pattern"],
        ))

    return trend


@router.get("/step-yield-ranking", response_model=list[StepYieldRanking])
async def get_step_yield_ranking(limit: int = Query(20)):
    results = await DataStore.aggregate_defects_by_step([
        {
            "$group": {
                "_id": "$step_id",
                "total_defects": {"$sum": 1},
                "wafers_affected": {"$addToSet": "$wafer_id"},
            }
        },
    ])

    step_info_list = await DataStore.find_process_steps()
    step_map = {s["step_id"]: s for s in step_info_list}

    wafer_count = await DataStore.count_wafers()

    rankings = []
    for r in results:
        step_id = r["_id"]
        info = step_map.get(step_id, {})
        total_defects = r["total_defects"]
        affected = len(r["wafers_affected"])
        defect_rate = affected / max(wafer_count, 1)
        yield_rate = max(0, (1 - defect_rate)) * 100

        rankings.append(StepYieldRanking(
            step_id=step_id,
            step_name=info.get("step_name", step_id),
            yield_rate=round(yield_rate, 2),
            defect_count=total_defects,
        ))

    rankings.sort(key=lambda x: x.yield_rate)
    return rankings[:limit]


@router.get("/equipment-anomaly-ranking", response_model=list[EquipmentAnomalyRanking])
async def get_equipment_anomaly_ranking(limit: int = Query(20)):
    results = await DataStore.aggregate_defects_by_step([
        {
            "$group": {
                "_id": "$step_id",
                "total_defects": {"$sum": 1},
                "wafers_affected": {"$addToSet": "$wafer_id"},
            }
        },
    ])

    step_defect_map = {r["_id"]: r for r in results}

    step_info_list = await DataStore.find_process_steps()

    equipment_data = {}
    for step in step_info_list:
        eid = step.get("equipment_id", "UNKNOWN")
        sid = step["step_id"]
        baseline = step.get("baseline_defect_rate", 0.01)

        if eid not in equipment_data:
            equipment_data[eid] = {
                "equipment_id": eid,
                "equipment_name": step.get("equipment_name", eid),
                "total_defects": 0,
                "total_wafers": set(),
                "baseline_sum": 0,
                "step_count": 0,
                "alert_count": 0,
            }

        step_defect = step_defect_map.get(sid, {})
        equipment_data[eid]["total_defects"] += step_defect.get("total_defects", 0)
        for w in step_defect.get("wafers_affected", []):
            equipment_data[eid]["total_wafers"].add(w)
        equipment_data[eid]["baseline_sum"] += baseline
        equipment_data[eid]["step_count"] += 1

    alert_results = await DataStore.aggregate_alerts([
        {"$match": {"level": 1, "status": "active"}},
        {"$group": {"_id": "$step_id", "count": {"$sum": 1}}},
    ])
    step_alert_map = {r["_id"]: r["count"] for r in alert_results}

    for step in step_info_list:
        eid = step.get("equipment_id", "UNKNOWN")
        sid = step["step_id"]
        equipment_data[eid]["alert_count"] += step_alert_map.get(sid, 0)

    rankings = []
    for eid, data in equipment_data.items():
        avg_baseline = data["baseline_sum"] / max(data["step_count"], 1)
        actual_rate = data["total_defects"] / max(len(data["total_wafers"]), 1)
        anomaly_score = actual_rate / max(avg_baseline, 0.001)
        defect_contribution = data["total_defects"]

        rankings.append(EquipmentAnomalyRanking(
            equipment_id=eid,
            equipment_name=data["equipment_name"],
            anomaly_score=round(anomaly_score, 2),
            defect_contribution=float(defect_contribution),
            alert_count=data["alert_count"],
        ))

    rankings.sort(key=lambda x: x.anomaly_score, reverse=True)
    return rankings[:limit]


@router.get("/summary")
async def get_dashboard_summary():
    total_wafers = await DataStore.count_wafers()
    total_defects = await DataStore.count_defects()
    risk_wafers = await DataStore.count_wafers({"status": "risk"})
    active_alerts = await DataStore.count_alerts({"status": "active"})

    level1_alerts = await DataStore.count_alerts({"level": 1, "status": "active"})
    level2_alerts = await DataStore.count_alerts({"level": 2, "status": "active"})

    yield_result = await DataStore.aggregate_yield([
        {"$group": {"_id": None, "avg_yield": {"$avg": "$predicted_yield"}}}
    ])
    avg_yield = yield_result[0]["avg_yield"] if yield_result else 0

    return {
        "total_wafers": total_wafers,
        "total_defects": total_defects,
        "risk_wafers": risk_wafers,
        "active_alerts": active_alerts,
        "level1_alerts": level1_alerts,
        "level2_alerts": level2_alerts,
        "avg_yield": round(avg_yield, 2) if avg_yield else None,
        "risk_rate": round(risk_wafers / max(total_wafers, 1) * 100, 2),
    }
