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

class CNNClassificationRequest(BaseModel):
    defect_id: str

class CNNClassificationResponse(BaseModel):
    defect_id: str
    predicted_type: str
    confidence: float
    all_probabilities: Optional[dict] = None
    model_name: Optional[str] = None
    inference_time_ms: Optional[float] = None
    timestamp: datetime

class CNNSubtypeResponse(BaseModel):
    defect_id: str
    main_type: str
    main_confidence: float
    sub_type: Optional[str] = None
    sub_confidence: Optional[float] = None
    feature_vector: Optional[List[float]] = None
    timestamp: datetime

class SensorDataPoint(BaseModel):
    timestamp: datetime
    temperature: float
    pressure: float
    rf_power: float
    gas_flow: float = 0.0

class VirtualMetrologyRequest(BaseModel):
    wafer_id: str
    step_id: str

class VirtualMetrologyResponse(BaseModel):
    wafer_id: str
    step_id: str
    predicted_film_thickness: Optional[float] = None
    predicted_cd: Optional[float] = None
    actual_film_thickness: Optional[float] = None
    actual_cd: Optional[float] = None
    model_used: Optional[str] = None
    confidence: Optional[float] = None
    sensor_features: Optional[dict] = None
    timestamp: datetime

class SPCDataPoint(BaseModel):
    timestamp: datetime
    value: float
    is_predicted: bool
    ucl: Optional[float] = None
    lcl: Optional[float] = None
    cl: Optional[float] = None

class SPCChartResponse(BaseModel):
    step_id: str
    metric: str
    data_points: List[SPCDataPoint]
    ucl: float
    lcl: float
    cl: float

class HotspotRegion(BaseModel):
    region_id: str
    x: float
    y: float
    radius: float
    risk_score: float
    risk_level: str
    pattern_type: Optional[str] = None
    description: Optional[str] = None

class HotspotDetectionRequest(BaseModel):
    wafer_id: str
    design_layout_id: Optional[str] = None

class HotspotDetectionResponse(BaseModel):
    wafer_id: str
    hotspot_regions: List[HotspotRegion]
    total_hotspots: int
    high_risk_count: int
    model_used: Optional[str] = None
    timestamp: datetime

class MaterialBatchCreate(BaseModel):
    material_type: str
    batch_id: str
    supplier: Optional[str] = None
    received_date: Optional[datetime] = None
    expiry_date: Optional[datetime] = None
    properties: Optional[dict] = None

class MaterialBatchResponse(BaseModel):
    material_type: str
    batch_id: str
    supplier: Optional[str] = None
    received_date: Optional[datetime] = None
    expiry_date: Optional[datetime] = None
    properties: Optional[dict] = None
    material_id: str
    created_at: datetime

class MaterialBindingRequest(BaseModel):
    wafer_id: str
    material_type: str
    material_batch_id: str

class CorrelationTestResult(BaseModel):
    material_type: str
    material_batch_id: str
    test_method: str
    statistic: float
    p_value: float
    is_significant: bool
    affected_wafer_count: int
    total_wafers_with_material: int

class TraceabilityAnalysisRequest(BaseModel):
    wafer_ids: Optional[List[str]] = None
    batch_id: Optional[str] = None
    time_window_hours: int = 168

class ClassificationFeedbackRequest(BaseModel):
    defect_id: str
    correct_type: str
    correct_subtype: Optional[str] = None

class ClassificationFeedbackResponse(BaseModel):
    defect_id: str
    original_predicted_type: Optional[str] = None
    correct_type: str
    correct_subtype: Optional[str] = None
    timestamp: datetime

class IncrementalLearnResponse(BaseModel):
    updated: bool
    new_types_added: List[str]
    current_class_labels: List[str]
    current_num_classes: int

class FeedbackStatsResponse(BaseModel):
    feedback_count: int
    buffer_size: int
    class_labels: List[str]
    num_classes: int

class ConceptDriftResponse(BaseModel):
    film_drift: str
    cd_drift: str
    film_mean_error: float
    cd_mean_error: float
    samples_checked: int
    retrain_triggered: bool

class DriftInfoResponse(BaseModel):
    drift_status: dict
    retrain_count: int
    film_offset_correction: float
    cd_offset_correction: float
    history_size: int
    calibration_window: int
    drift_threshold: float

class TraceChainResponse(BaseModel):
    wafer_id: str
    direct_bindings: List[dict]
    inferred_bindings: List[dict]
    probabilistic_associations: List[dict]
    chain_completeness: float
    has_missing_data: bool

class LayoutStatsResponse(BaseModel):
    layout_enabled: bool
    false_positive_reduction_count: int
    min_pattern_density: float
    max_feature_spacing: float

class TraceabilityAnalysisResponse(BaseModel):
    suspicious_materials: List[CorrelationTestResult]
    analysis_summary: dict
    timestamp: datetime

class ONNXInferenceStats(BaseModel):
    engine: str
    model_path: str
    ready: bool
    providers: List[str]

class MLflowModelVersion(BaseModel):
    model_name: str
    version: str
    run_id: Optional[str] = None
    status: Optional[str] = None

class MLflowModelVersionsResponse(BaseModel):
    mlflow_enabled: bool
    versions: List[MLflowModelVersion]

class MLflowRegisterResponse(BaseModel):
    model_name: str
    version: Optional[str] = None
    run_id: Optional[str] = None
    status: Optional[str] = None
    error: Optional[str] = None
