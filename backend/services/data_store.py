from database import db, db_connected
from services.demo_data import (
    get_mem_wafers, get_mem_defects, get_mem_process_steps,
    get_mem_alerts, get_mem_yield_predictions,
    add_mem_defects, add_mem_wafer, add_mem_alert,
    add_mem_yield_prediction, update_mem_wafer,
)


class DataStore:
    @staticmethod
    def is_db():
        return db_connected

    @staticmethod
    async def find_wafers(query=None, sort=None, limit=1000):
        if db_connected:
            cursor = db.wafers.find(query or {})
            if sort:
                cursor = cursor.sort(sort)
            return await cursor.to_list(limit)
        wafers = get_mem_wafers()
        if query:
            wafers = [w for w in wafers if all(w.get(k) == v for k, v in query.items())]
        return wafers[:limit]

    @staticmethod
    async def find_one_wafer(query):
        if db_connected:
            return await db.wafers.find_one(query)
        for w in get_mem_wafers():
            if all(w.get(k) == v for k, v in query.items()):
                return w
        return None

    @staticmethod
    async def insert_wafer(doc):
        if db_connected:
            return await db.wafers.insert_one(doc)
        add_mem_wafer(doc)

    @staticmethod
    async def update_wafer(wafer_id, updates):
        if db_connected:
            return await db.wafers.update_one({"wafer_id": wafer_id}, {"$set": updates})
        update_mem_wafer(wafer_id, updates)

    @staticmethod
    async def count_wafers(query=None):
        if db_connected:
            return await db.wafers.count_documents(query or {})
        wafers = get_mem_wafers()
        if query:
            return sum(1 for w in wafers if all(w.get(k) == v for k, v in query.items()))
        return len(wafers)

    @staticmethod
    async def find_defects(query=None, sort=None, limit=10000):
        if db_connected:
            cursor = db.defects.find(query or {})
            if sort:
                cursor = cursor.sort(sort)
            return await cursor.to_list(limit)
        defects = get_mem_defects()
        if query:
            filtered = defects
            for k, v in query.items():
                if k == "timestamp" and isinstance(v, dict):
                    if "$gte" in v:
                        filtered = [d for d in filtered if d.get("timestamp") and d["timestamp"] >= v["$gte"]]
                else:
                    filtered = [d for d in filtered if d.get(k) == v]
            return filtered[:limit]
        return defects[:limit]

    @staticmethod
    async def find_one_defect(query):
        if db_connected:
            return await db.defects.find_one(query)
        for d in get_mem_defects():
            if all(d.get(k) == v for k, v in query.items()):
                return d
        return None

    @staticmethod
    async def insert_defect(doc):
        if db_connected:
            return await db.defects.insert_one(doc)
        add_mem_defects([doc])

    @staticmethod
    async def insert_defects(docs):
        if db_connected:
            return await db.defects.insert_many(docs)
        add_mem_defects(docs)

    @staticmethod
    async def count_defects(query=None):
        if db_connected:
            return await db.defects.count_documents(query or {})
        defects = get_mem_defects()
        if query:
            return sum(1 for d in defects if all(d.get(k) == v for k, v in query.items()))
        return len(defects)

    @staticmethod
    async def aggregate_defects(pipeline):
        if db_connected:
            return await db.defects.aggregate(pipeline).to_list(10000)
        from collections import Counter
        defects = get_mem_defects()
        if not pipeline:
            return []
        result_map = {}
        for d in defects:
            date_str = d.get("timestamp", datetime.utcnow()).strftime("%Y-%m-%d") if d.get("timestamp") else "unknown"
            dtype = d.get("defect_type", "particle")
            key = (date_str, dtype)
            result_map[key] = result_map.get(key, 0) + 1
        results = []
        for (date_str, dtype), count in result_map.items():
            results.append({"_id": {"date": date_str, "defect_type": dtype}, "count": count})
        return results

    @staticmethod
    async def find_process_steps(query=None):
        if db_connected:
            return await db.process_steps.find(query or {}).to_list(200)
        steps = get_mem_process_steps()
        if query:
            return [s for s in steps if all(s.get(k) == v for k, v in query.items())]
        return steps

    @staticmethod
    async def find_one_process_step(query):
        if db_connected:
            return await db.process_steps.find_one(query)
        for s in get_mem_process_steps():
            if all(s.get(k) == v for k, v in query.items()):
                return s
        return None

    @staticmethod
    async def find_alerts(query=None, sort=None, limit=200):
        if db_connected:
            cursor = db.alerts.find(query or {})
            if sort:
                cursor = cursor.sort(sort)
            return await cursor.to_list(limit)
        alerts = get_mem_alerts()
        if query:
            filtered = alerts
            for k, v in query.items():
                filtered = [a for a in filtered if a.get(k) == v]
            return filtered[:limit]
        return alerts[:limit]

    @staticmethod
    async def insert_alert(doc):
        if db_connected:
            return await db.alerts.insert_one(doc)
        add_mem_alert(doc)

    @staticmethod
    async def update_alert(alert_id, updates):
        if db_connected:
            return await db.alerts.update_one({"alert_id": alert_id}, {"$set": updates})
        for a in get_mem_alerts():
            if a.get("alert_id") == alert_id:
                a.update(updates)
                break

    @staticmethod
    async def count_alerts(query=None):
        if db_connected:
            return await db.alerts.count_documents(query or {})
        alerts = get_mem_alerts()
        if query:
            return sum(1 for a in alerts if all(a.get(k) == v for k, v in query.items()))
        return len(alerts)

    @staticmethod
    async def aggregate_alerts(pipeline):
        if db_connected:
            return await db.alerts.aggregate(pipeline).to_list(100)
        alerts = get_mem_alerts()
        match_stage = {}
        group_id_field = None
        for stage in pipeline:
            if "$match" in stage:
                match_stage = stage["$match"]
            if "$group" in stage:
                group_id_field = stage["$group"].get("_id")
        filtered = alerts
        if match_stage:
            filtered = [a for a in alerts if all(a.get(k) == v for k, v in match_stage.items())]
        if group_id_field and group_id_field != None:
            if isinstance(group_id_field, str) and group_id_field.startswith("$"):
                field_name = group_id_field[1:]
                result_map = {}
                for a in filtered:
                    key = a.get(field_name, None)
                    result_map[key] = result_map.get(key, 0) + 1
                return [{"_id": k, "count": v} for k, v in result_map.items()]
        result_map = {}
        for a in filtered:
            level = a.get("level", 0)
            status = a.get("status", "unknown")
            key = (level, status)
            result_map[key] = result_map.get(key, 0) + 1
        return [{"_id": {"level": k[0], "status": k[1]}, "count": v} for k, v in result_map.items()]

    @staticmethod
    async def insert_yield_prediction(doc):
        if db_connected:
            return await db.yield_predictions.insert_one(doc)
        add_mem_yield_prediction(doc)

    @staticmethod
    async def find_yield_predictions(query=None, sort=None, limit=10):
        if db_connected:
            cursor = db.yield_predictions.find(query or {})
            if sort:
                cursor = cursor.sort(sort)
            return await cursor.to_list(limit)
        preds = get_mem_yield_predictions()
        if query:
            preds = [p for p in preds if all(p.get(k) == v for k, v in query.items())]
        if sort:
            for sort_key, sort_dir in reversed(sort):
                preds = sorted(preds, key=lambda p: p.get(sort_key, ""), reverse=(sort_dir == -1))
        return preds[:limit]

    @staticmethod
    async def aggregate_yield(pipeline):
        if db_connected:
            return await db.yield_predictions.aggregate(pipeline).to_list(1)
        preds = get_mem_yield_predictions()
        if not preds:
            return []
        avg_yield = sum(p.get("predicted_yield", 0) for p in preds) / len(preds)
        return [{"_id": None, "avg_yield": avg_yield}]

    @staticmethod
    async def insert_root_cause(doc):
        if db_connected:
            return await db.root_cause_analyses.insert_one(doc)

    @staticmethod
    async def find_root_causes(query=None, sort=None, limit=10):
        if db_connected:
            cursor = db.root_cause_analyses.find(query or {})
            if sort:
                cursor = cursor.sort(sort)
            return await cursor.to_list(limit)
        return []

    @staticmethod
    async def aggregate_defects_by_step(pipeline):
        if db_connected:
            return await db.defects.aggregate(pipeline).to_list(200)
        defects = get_mem_defects()
        step_data = {}
        for d in defects:
            sid = d.get("step_id", "unknown")
            if sid not in step_data:
                step_data[sid] = {"total_defects": 0, "wafers": set()}
            step_data[sid]["total_defects"] += 1
            step_data[sid]["wafers"].add(d.get("wafer_id", ""))
        return [
            {"_id": sid, "total_defects": data["total_defects"], "wafers_affected": list(data["wafers"])}
            for sid, data in step_data.items()
        ]


from datetime import datetime
