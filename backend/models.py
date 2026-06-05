from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime
from enum import Enum


class DefectType(str, Enum):
    PARTICLE = "particle"
    SCRATCH = "scratch"
    PATTERN = "pattern"


class AlertLevel(int, Enum):
    PROCESS_ALERT = 1
    BATCH_ALERT = 2


class AlertStatus(str, Enum):
    ACTIVE = "active"
    ACKNOWLEDGED = "acknowledged"
    RESOLVED = "resolved"


class WaferStatus(str, Enum):
    IN_PROCESS = "in_process"
    COMPLETED = "completed"
    RISK = "risk"
    SCRAPPED = "scrapped"


class DefectCreate(BaseModel):
    wafer_id: str
    step_id: str
    defect_type: DefectType
    x: float = Field(..., ge=-150, le=150)
    y: float = Field(..., ge=-150, le=150)
    severity: float = Field(1.0, ge=0, le=10)
    timestamp: Optional[datetime] = None


class DefectResponse(BaseModel):
    defect_id: str
    wafer_id: str
    step_id: str
    defect_type: DefectType
    x: float
    y: float
    severity: float
    timestamp: datetime
    sem_image_url: Optional[str] = None
    process_trace: Optional[List[dict]] = None


class WaferCreate(BaseModel):
    wafer_id: str
    batch_id: str
    total_steps: int = 200
    current_step: int = 0


class WaferResponse(BaseModel):
    wafer_id: str
    batch_id: str
    total_steps: int
    current_step: int
    status: WaferStatus
    predicted_yield: Optional[float] = None
    created_at: datetime
    updated_at: datetime


class YieldPredictionRequest(BaseModel):
    wafer_id: str


class YieldPredictionResponse(BaseModel):
    wafer_id: str
    predicted_yield: float
    is_risk: bool
    feature_importance: Optional[dict] = None
    model_used: Optional[str] = None
    imputed_features: Optional[list] = None
    timestamp: datetime


class RootCauseRequest(BaseModel):
    step_id: str
    time_window_hours: int = 24


class RootCauseResponse(BaseModel):
    step_id: str
    pattern_type: str
    root_equipment: Optional[str] = None
    root_params: Optional[dict] = None
    confidence: float
    details: Optional[dict] = None
    timestamp: datetime


class AlertCreate(BaseModel):
    level: AlertLevel
    message: str
    wafer_id: Optional[str] = None
    step_id: Optional[str] = None
    batch_id: Optional[str] = None


class AlertResponse(BaseModel):
    alert_id: str
    level: AlertLevel
    message: str
    wafer_id: Optional[str] = None
    step_id: Optional[str] = None
    batch_id: Optional[str] = None
    status: AlertStatus
    timestamp: datetime


class DefectStat(BaseModel):
    date: str
    total_defects: int
    particle_count: int
    scratch_count: int
    pattern_count: int


class StepYieldRanking(BaseModel):
    step_id: str
    step_name: str
    yield_rate: float
    defect_count: int


class EquipmentAnomalyRanking(BaseModel):
    equipment_id: str
    equipment_name: str
    anomaly_score: float
    defect_contribution: float
    alert_count: int
