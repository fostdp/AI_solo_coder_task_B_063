from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import os
from database import ensure_indexes, db_connected
from routers import defects, yield_predict, root_cause, alerts, dashboard, classifier, virtual_metrology, hotspot, material
from services.demo_data import load_demo_data
from services.redis_streams import stream_bus
from modules.mqtt_ingestor import mqtt_ingestor
from modules.alarm_aggregator import alarm_aggregator
from modules.defect_classifier import defect_classifier_module
from modules.material_tracer import material_trace_module

app = FastAPI(
    title="半导体晶圆缺陷检测与良率预测系统",
    description="Wafer Defect Detection & Yield Prediction System",
    version="2.0.0",
)

app.add_middleware(GZipMiddleware, minimum_size=1000)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8000", "http://127.0.0.1:8000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

frontend_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend")
if os.path.exists(frontend_path):
    app.mount("/static", StaticFiles(directory=frontend_path), name="static")


@app.on_event("startup")
async def startup_event():
    await ensure_indexes()
    if db_connected:
        await load_demo_data()
        await material_trace_module.generate_demo_bindings()

    redis_ok = await stream_bus.connect()
    if redis_ok:
        await stream_bus.start_consumers()

    await mqtt_ingestor.start()
    await alarm_aggregator.start()


@app.on_event("shutdown")
async def shutdown_event():
    await alarm_aggregator.stop()
    await mqtt_ingestor.stop()
    await stream_bus.disconnect()


app.include_router(defects.router, prefix="/api/defects", tags=["defects"])
app.include_router(yield_predict.router, prefix="/api/yield", tags=["yield"])
app.include_router(root_cause.router, prefix="/api/root-cause", tags=["root-cause"])
app.include_router(alerts.router, prefix="/api/alerts", tags=["alerts"])
app.include_router(dashboard.router, prefix="/api/dashboard", tags=["dashboard"])
app.include_router(classifier.router, prefix="/api/classifier", tags=["classifier"])
app.include_router(virtual_metrology.router, prefix="/api/virtual-metrology", tags=["virtual-metrology"])
app.include_router(hotspot.router, prefix="/api/hotspot", tags=["hotspot"])
app.include_router(material.router, prefix="/api/material", tags=["material"])


@app.get("/")
async def serve_frontend():
    index_path = os.path.join(frontend_path, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "Wafer Defect Detection System API", "docs": "/docs"}


@app.get("/api/health")
async def health_check():
    return {
        "status": "healthy",
        "service": "wafer-defect-detection",
        "version": "2.0.0",
        "db_connected": db_connected,
        "redis_connected": stream_bus.is_connected,
        "mqtt_ingestor": mqtt_ingestor.get_stats(),
        "cnn_classifier": defect_classifier_module.get_stats(),
    }
