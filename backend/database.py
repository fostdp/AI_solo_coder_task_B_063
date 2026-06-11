from motor.motor_asyncio import AsyncIOMotorClient
from datetime import datetime
import os

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
DATABASE_NAME = "wafer_defect_db"

client = AsyncIOMotorClient(MONGO_URI, serverSelectionTimeoutMS=3000)
db = client[DATABASE_NAME]

db_connected = False


def get_database():
    return db


async def check_connection():
    global db_connected
    try:
        await client.admin.command('ping')
        db_connected = True
        return True
    except Exception as e:
        db_connected = False
        print(f"[{datetime.now()}] MongoDB connection failed: {e}")
        return False


async def ensure_indexes():
    global db_connected
    connected = await check_connection()
    if not connected:
        print(f"[{datetime.now()}] Skipping index creation - MongoDB not available")
        return

    try:
        collections = await db.list_collection_names()

        if "defects" not in collections:
            await db.create_collection("defects")
        await db.defects.create_index("wafer_id")
        await db.defects.create_index("step_id")
        await db.defects.create_index("defect_type")
        await db.defects.create_index("timestamp")
        await db.defects.create_index([("wafer_id", 1), ("step_id", 1)])

        if "wafers" not in collections:
            await db.create_collection("wafers")
        await db.wafers.create_index("wafer_id", unique=True)
        await db.wafers.create_index("batch_id")
        await db.wafers.create_index("status")

        if "process_steps" not in collections:
            await db.create_collection("process_steps")
        await db.process_steps.create_index("step_id", unique=True)
        await db.process_steps.create_index("equipment_id")

        if "alerts" not in collections:
            await db.create_collection("alerts")
        await db.alerts.create_index("level")
        await db.alerts.create_index("timestamp")
        await db.alerts.create_index("status")

        if "yield_predictions" not in collections:
            await db.create_collection("yield_predictions")
        await db.yield_predictions.create_index("wafer_id")
        await db.yield_predictions.create_index("timestamp")

        if "root_cause_analyses" not in collections:
            await db.create_collection("root_cause_analyses")
        await db.root_cause_analyses.create_index("step_id")
        await db.root_cause_analyses.create_index("timestamp")

        if "daily_stats" not in collections:
            await db.create_collection("daily_stats")
        await db.daily_stats.create_index("date")
        await db.daily_stats.create_index("step_id")

        if "cnn_classifications" not in collections:
            await db.create_collection("cnn_classifications")
        await db.cnn_classifications.create_index("defect_id")
        await db.cnn_classifications.create_index("timestamp")

        if "virtual_metrology" not in collections:
            await db.create_collection("virtual_metrology")
        await db.virtual_metrology.create_index("wafer_id")
        await db.virtual_metrology.create_index("step_id")
        await db.virtual_metrology.create_index("timestamp")

        if "sensor_data" not in collections:
            await db.create_collection("sensor_data")
        await db.sensor_data.create_index("step_id")
        await db.sensor_data.create_index("timestamp")

        if "hotspot_detections" not in collections:
            await db.create_collection("hotspot_detections")
        await db.hotspot_detections.create_index("wafer_id")
        await db.hotspot_detections.create_index("timestamp")

        if "material_batches" not in collections:
            await db.create_collection("material_batches")
        await db.material_batches.create_index("material_id", unique=True)
        await db.material_batches.create_index("material_type")
        await db.material_batches.create_index("batch_id")

        if "material_bindings" not in collections:
            await db.create_collection("material_bindings")
        await db.material_bindings.create_index("wafer_id")
        await db.material_bindings.create_index("material_batch_id")
        await db.material_bindings.create_index([("wafer_id", 1), ("material_type", 1)])

        print(f"[{datetime.now()}] Database indexes ensured.")
    except Exception as e:
        print(f"[{datetime.now()}] Error ensuring indexes: {e}")
