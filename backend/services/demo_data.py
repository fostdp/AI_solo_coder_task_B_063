import math
import random
from datetime import datetime, timedelta
from database import db, db_connected


PROCESS_STEPS = [
    {"step_id": "STEP-001", "step_name": "光刻1-关键层", "equipment_id": "EQ-LITHO-01", "equipment_name": "ASML光刻机A", "baseline_defect_rate": 0.005, "process_type": "lithography"},
    {"step_id": "STEP-002", "step_name": "光刻2-金属层", "equipment_id": "EQ-LITHO-02", "equipment_name": "ASML光刻机B", "baseline_defect_rate": 0.004, "process_type": "lithography"},
    {"step_id": "STEP-003", "step_name": "光刻3-通孔层", "equipment_id": "EQ-LITHO-01", "equipment_name": "ASML光刻机A", "baseline_defect_rate": 0.006, "process_type": "lithography"},
    {"step_id": "STEP-004", "step_name": "刻蚀1-栅极", "equipment_id": "EQ-ETCH-01", "equipment_name": "LAM刻蚀机A", "baseline_defect_rate": 0.008, "process_type": "etching"},
    {"step_id": "STEP-005", "step_name": "刻蚀2-金属", "equipment_id": "EQ-ETCH-02", "equipment_name": "LAM刻蚀机B", "baseline_defect_rate": 0.007, "process_type": "etching"},
    {"step_id": "STEP-006", "step_name": "刻蚀3-接触孔", "equipment_id": "EQ-ETCH-01", "equipment_name": "LAM刻蚀机A", "baseline_defect_rate": 0.009, "process_type": "etching"},
    {"step_id": "STEP-007", "step_name": "沉积1-栅氧化", "equipment_id": "EQ-CVD-01", "equipment_name": "AMAT CVD A", "baseline_defect_rate": 0.003, "process_type": "deposition"},
    {"step_id": "STEP-008", "step_name": "沉积2-金属层", "equipment_id": "EQ-CVD-02", "equipment_name": "AMAT PVD A", "baseline_defect_rate": 0.006, "process_type": "deposition"},
    {"step_id": "STEP-009", "step_name": "沉积3-钝化层", "equipment_id": "EQ-CVD-01", "equipment_name": "AMAT CVD A", "baseline_defect_rate": 0.004, "process_type": "deposition"},
    {"step_id": "STEP-010", "step_name": "CMP1-氧化物", "equipment_id": "EQ-CMP-01", "equipment_name": "CMP研磨机A", "baseline_defect_rate": 0.01, "process_type": "cmp"},
    {"step_id": "STEP-011", "step_name": "CMP2-金属铜", "equipment_id": "EQ-CMP-02", "equipment_name": "CMP研磨机B", "baseline_defect_rate": 0.012, "process_type": "cmp"},
    {"step_id": "STEP-012", "step_name": "CMP3-最终抛光", "equipment_id": "EQ-CMP-01", "equipment_name": "CMP研磨机A", "baseline_defect_rate": 0.008, "process_type": "cmp"},
    {"step_id": "STEP-013", "step_name": "离子注入1", "equipment_id": "EQ-IMPL-01", "equipment_name": "离子注入机A", "baseline_defect_rate": 0.003, "process_type": "implant"},
    {"step_id": "STEP-014", "step_name": "离子注入2", "equipment_id": "EQ-IMPL-02", "equipment_name": "离子注入机B", "baseline_defect_rate": 0.004, "process_type": "implant"},
    {"step_id": "STEP-015", "step_name": "退火1", "equipment_id": "EQ-RTP-01", "equipment_name": "RTP炉A", "baseline_defect_rate": 0.002, "process_type": "annealing"},
    {"step_id": "STEP-016", "step_name": "清洗1-预光刻", "equipment_id": "EQ-CLEAN-01", "equipment_name": "湿法清洗机A", "baseline_defect_rate": 0.005, "process_type": "cleaning"},
    {"step_id": "STEP-017", "step_name": "清洗2-后刻蚀", "equipment_id": "EQ-CLEAN-02", "equipment_name": "湿法清洗机B", "baseline_defect_rate": 0.006, "process_type": "cleaning"},
    {"step_id": "STEP-018", "step_name": "清洗3-最终", "equipment_id": "EQ-CLEAN-01", "equipment_name": "湿法清洗机A", "baseline_defect_rate": 0.004, "process_type": "cleaning"},
    {"step_id": "STEP-019", "step_name": "检测1-AOI", "equipment_id": "EQ-AOI-01", "equipment_name": "KLA检测机A", "baseline_defect_rate": 0.001, "process_type": "inspection"},
    {"step_id": "STEP-020", "step_name": "检测2-电子束", "equipment_id": "EQ-AOI-02", "equipment_name": "KLA检测机B", "baseline_defect_rate": 0.001, "process_type": "inspection"},
]

DEFECT_PROFILES = {
    "lithography": {"particle": 0.3, "scratch": 0.2, "pattern": 0.5},
    "etching": {"particle": 0.5, "scratch": 0.3, "pattern": 0.2},
    "deposition": {"particle": 0.6, "scratch": 0.2, "pattern": 0.2},
    "cmp": {"particle": 0.3, "scratch": 0.5, "pattern": 0.2},
    "implant": {"particle": 0.5, "scratch": 0.2, "pattern": 0.3},
    "annealing": {"particle": 0.6, "scratch": 0.2, "pattern": 0.2},
    "cleaning": {"particle": 0.8, "scratch": 0.1, "pattern": 0.1},
    "inspection": {"particle": 0.3, "scratch": 0.3, "pattern": 0.4},
}

WAFER_RADIUS = 150.0

_mem_wafers = None
_mem_defects = None
_mem_process_steps = None
_mem_alerts = None
_mem_yield_predictions = None


def _random_point(radius):
    r = radius * math.sqrt(random.random())
    theta = 2 * math.pi * random.random()
    return r * math.cos(theta), r * math.sin(theta)


def _gen_defects(wafer_id, step, count, timestamp):
    profile = DEFECT_PROFILES.get(step["process_type"], {"particle": 0.4, "scratch": 0.3, "pattern": 0.3})
    types = list(profile.keys())
    weights = list(profile.values())
    defects = []
    for _ in range(count):
        x, y = _random_point(WAFER_RADIUS)
        dtype = random.choices(types, weights=weights, k=1)[0]
        severity = round(random.uniform(0.5, 5.0), 2)
        if dtype == "pattern":
            severity *= 1.5
        defects.append({
            "defect_id": f"DEF-{random.randint(10000000, 99999999)}",
            "wafer_id": wafer_id,
            "step_id": step["step_id"],
            "defect_type": dtype,
            "x": round(x, 2),
            "y": round(y, 2),
            "severity": round(min(severity, 10.0), 2),
            "timestamp": timestamp,
        })
    return defects


def _ensure_mem_data():
    global _mem_wafers, _mem_defects, _mem_process_steps, _mem_alerts, _mem_yield_predictions

    if _mem_wafers is not None:
        return

    random.seed(42)
    _mem_process_steps = PROCESS_STEPS[:]

    _mem_wafers = []
    for i in range(30):
        batch_id = f"BATCH-2026-06{(i % 5) + 1:02d}"
        status = "in_process"
        if i >= 25:
            status = "risk"
        elif i >= 20:
            status = "completed"
        _mem_wafers.append({
            "wafer_id": f"WF-{i+1:04d}",
            "batch_id": batch_id,
            "total_steps": 200,
            "current_step": random.randint(10, 200),
            "status": status,
            "predicted_yield": None,
            "created_at": datetime.utcnow() - timedelta(days=random.randint(1, 5)),
            "updated_at": datetime.utcnow(),
        })

    _mem_defects = []
    for wafer in _mem_wafers:
        num_steps = random.randint(5, 15)
        selected_steps = random.sample(PROCESS_STEPS, num_steps)
        for step in selected_steps:
            base_count = random.randint(2, 12)
            if random.random() < 0.05:
                base_count = random.randint(20, 60)
            ts = datetime.utcnow() - timedelta(
                days=random.randint(0, 7),
                hours=random.randint(0, 23),
                minutes=random.randint(0, 59),
            )
            defects = _gen_defects(wafer["wafer_id"], step, base_count, ts)
            _mem_defects.extend(defects)

    _mem_alerts = [
        {"alert_id": "ALT-10000001", "level": 1, "message": "一级工序告警: 工序 STEP-010 缺陷率 0.0250 超过基线 0.0100 的 3σ (0.0180)", "step_id": "STEP-010", "status": "active", "timestamp": datetime.utcnow() - timedelta(hours=2)},
        {"alert_id": "ALT-10000002", "level": 2, "message": "二级批次告警: 晶圆 WF-0026 (批次 BATCH-2026-0601) 预测良率 82.3% 低于85%阈值", "wafer_id": "WF-0026", "batch_id": "BATCH-2026-0601", "status": "active", "timestamp": datetime.utcnow() - timedelta(hours=1)},
        {"alert_id": "ALT-10000003", "level": 1, "message": "一级工序告警: 工序 STEP-011 缺陷率 0.0320 超过基线 0.0120 的 3σ (0.0210)", "step_id": "STEP-011", "status": "acknowledged", "timestamp": datetime.utcnow() - timedelta(hours=5)},
    ]

    _mem_yield_predictions = []

    random.seed()


def get_mem_wafers():
    _ensure_mem_data()
    return _mem_wafers


def get_mem_defects():
    _ensure_mem_data()
    return _mem_defects


def get_mem_process_steps():
    _ensure_mem_data()
    return _mem_process_steps


def get_mem_alerts():
    _ensure_mem_data()
    return _mem_alerts


def get_mem_yield_predictions():
    _ensure_mem_data()
    return _mem_yield_predictions


def add_mem_defects(defects):
    _ensure_mem_data()
    _mem_defects.extend(defects)


def add_mem_wafer(wafer):
    _ensure_mem_data()
    _mem_wafers.append(wafer)


def add_mem_alert(alert):
    _ensure_mem_data()
    _mem_alerts.append(alert)


def add_mem_yield_prediction(prediction):
    _ensure_mem_data()
    _mem_yield_predictions.append(prediction)


def update_mem_wafer(wafer_id, updates):
    _ensure_mem_data()
    for w in _mem_wafers:
        if w["wafer_id"] == wafer_id:
            w.update(updates)
            break


async def load_demo_data():
    existing_steps = await db.process_steps.count_documents({})
    if existing_steps > 0:
        print("[Demo] Data already exists, skipping demo data load.")
        return

    print("[Demo] Loading demo data into MongoDB...")

    await db.process_steps.insert_many(PROCESS_STEPS)

    _ensure_mem_data()
    await db.wafers.insert_many(_mem_wafers)

    if _mem_defects:
        await db.defects.insert_many(_mem_defects)

    if _mem_alerts:
        await db.alerts.insert_many(_mem_alerts)

    print(f"[Demo] Loaded: {len(PROCESS_STEPS)} steps, {len(_mem_wafers)} wafers, {len(_mem_defects)} defects, {len(_mem_alerts)} alerts")
