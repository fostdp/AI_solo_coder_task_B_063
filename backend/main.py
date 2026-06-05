from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import os
from database import ensure_indexes, db_connected
from routers import defects, yield_predict, root_cause, alerts, dashboard
from services.demo_data import load_demo_data

app = FastAPI(
    title="半导体晶圆缺陷检测与良率预测系统",
    description="Wafer Defect Detection & Yield Prediction System",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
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


app.include_router(defects.router, prefix="/api/defects", tags=["defects"])
app.include_router(yield_predict.router, prefix="/api/yield", tags=["yield"])
app.include_router(root_cause.router, prefix="/api/root-cause", tags=["root-cause"])
app.include_router(alerts.router, prefix="/api/alerts", tags=["alerts"])
app.include_router(dashboard.router, prefix="/api/dashboard", tags=["dashboard"])


@app.get("/")
async def serve_frontend():
    index_path = os.path.join(frontend_path, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "Wafer Defect Detection System API", "docs": "/docs"}


@app.get("/api/health")
async def health_check():
    return {"status": "healthy", "service": "wafer-defect-detection", "db_connected": db_connected}
