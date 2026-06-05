db = db.getSiblingDB('wafer_defect_db');

db.createCollection('wafers');
db.createCollection('defects');
db.createCollection('process_steps');
db.createCollection('alerts');
db.createCollection('yield_predictions');
db.createCollection('root_cause_analyses');
db.createCollection('daily_stats');
db.createCollection('notifications');

db.wafers.createIndex({ wafer_id: 1 }, { unique: true });
db.wafers.createIndex({ batch_id: 1 });
db.wafers.createIndex({ status: 1 });

db.defects.createIndex({ wafer_id: 1 });
db.defects.createIndex({ step_id: 1 });
db.defects.createIndex({ defect_type: 1 });
db.defects.createIndex({ timestamp: 1 });
db.defects.createIndex({ wafer_id: 1, step_id: 1 });

db.process_steps.createIndex({ step_id: 1 }, { unique: true });
db.process_steps.createIndex({ equipment_id: 1 });

db.alerts.createIndex({ level: 1 });
db.alerts.createIndex({ timestamp: 1 });
db.alerts.createIndex({ status: 1 });

db.yield_predictions.createIndex({ wafer_id: 1 });
db.yield_predictions.createIndex({ timestamp: 1 });

db.root_cause_analyses.createIndex({ step_id: 1 });
db.root_cause_analyses.createIndex({ timestamp: 1 });

db.daily_stats.createIndex({ date: 1 });
db.daily_stats.createIndex({ step_id: 1 });

var processSteps = [
    { step_id: "STEP-001", step_name: "光刻1-关键层", equipment_id: "EQ-LITHO-01", equipment_name: "ASML光刻机A", baseline_defect_rate: 0.005, process_type: "lithography" },
    { step_id: "STEP-002", step_name: "光刻2-金属层", equipment_id: "EQ-LITHO-02", equipment_name: "ASML光刻机B", baseline_defect_rate: 0.004, process_type: "lithography" },
    { step_id: "STEP-003", step_name: "光刻3-通孔层", equipment_id: "EQ-LITHO-01", equipment_name: "ASML光刻机A", baseline_defect_rate: 0.006, process_type: "lithography" },
    { step_id: "STEP-004", step_name: "刻蚀1-栅极", equipment_id: "EQ-ETCH-01", equipment_name: "LAM刻蚀机A", baseline_defect_rate: 0.008, process_type: "etching" },
    { step_id: "STEP-005", step_name: "刻蚀2-金属", equipment_id: "EQ-ETCH-02", equipment_name: "LAM刻蚀机B", baseline_defect_rate: 0.007, process_type: "etching" },
    { step_id: "STEP-006", step_name: "刻蚀3-接触孔", equipment_id: "EQ-ETCH-01", equipment_name: "LAM刻蚀机A", baseline_defect_rate: 0.009, process_type: "etching" },
    { step_id: "STEP-007", step_name: "沉积1-栅氧化", equipment_id: "EQ-CVD-01", equipment_name: "AMAT CVD A", baseline_defect_rate: 0.003, process_type: "deposition" },
    { step_id: "STEP-008", step_name: "沉积2-金属层", equipment_id: "EQ-CVD-02", equipment_name: "AMAT PVD A", baseline_defect_rate: 0.006, process_type: "deposition" },
    { step_id: "STEP-009", step_name: "沉积3-钝化层", equipment_id: "EQ-CVD-01", equipment_name: "AMAT CVD A", baseline_defect_rate: 0.004, process_type: "deposition" },
    { step_id: "STEP-010", step_name: "CMP1-氧化物", equipment_id: "EQ-CMP-01", equipment_name: "CMP研磨机A", baseline_defect_rate: 0.01, process_type: "cmp" },
    { step_id: "STEP-011", step_name: "CMP2-金属铜", equipment_id: "EQ-CMP-02", equipment_name: "CMP研磨机B", baseline_defect_rate: 0.012, process_type: "cmp" },
    { step_id: "STEP-012", step_name: "CMP3-最终抛光", equipment_id: "EQ-CMP-01", equipment_name: "CMP研磨机A", baseline_defect_rate: 0.008, process_type: "cmp" },
    { step_id: "STEP-013", step_name: "离子注入1", equipment_id: "EQ-IMPL-01", equipment_name: "离子注入机A", baseline_defect_rate: 0.003, process_type: "implant" },
    { step_id: "STEP-014", step_name: "离子注入2", equipment_id: "EQ-IMPL-02", equipment_name: "离子注入机B", baseline_defect_rate: 0.004, process_type: "implant" },
    { step_id: "STEP-015", step_name: "退火1", equipment_id: "EQ-RTP-01", equipment_name: "RTP炉A", baseline_defect_rate: 0.002, process_type: "annealing" },
    { step_id: "STEP-016", step_name: "清洗1-预光刻", equipment_id: "EQ-CLEAN-01", equipment_name: "湿法清洗机A", baseline_defect_rate: 0.005, process_type: "cleaning" },
    { step_id: "STEP-017", step_name: "清洗2-后刻蚀", equipment_id: "EQ-CLEAN-02", equipment_name: "湿法清洗机B", baseline_defect_rate: 0.006, process_type: "cleaning" },
    { step_id: "STEP-018", step_name: "清洗3-最终", equipment_id: "EQ-CLEAN-01", equipment_name: "湿法清洗机A", baseline_defect_rate: 0.004, process_type: "cleaning" },
    { step_id: "STEP-019", step_name: "检测1-AOI", equipment_id: "EQ-AOI-01", equipment_name: "KLA检测机A", baseline_defect_rate: 0.001, process_type: "inspection" },
    { step_id: "STEP-020", step_name: "检测2-电子束", equipment_id: "EQ-AOI-02", equipment_name: "KLA检测机B", baseline_defect_rate: 0.001, process_type: "inspection" },
];

db.process_steps.insertMany(processSteps);

var batchIds = ["BATCH-2026-0601", "BATCH-2026-0602", "BATCH-2026-0603", "BATCH-2026-0604", "BATCH-2026-0605"];
var statuses = ["in_process", "in_process", "completed", "risk", "in_process"];
var currentSteps = [45, 78, 200, 120, 30];
var predictedYields = [null, null, 94.5, 82.3, null];

var wafers = [];
for (var i = 0; i < 50; i++) {
    var batchIdx = i % batchIds.length;
    var status = i < 45 ? statuses[batchIdx] : "risk";
    var wafer = {
        wafer_id: "WF-" + String(i + 1).padStart(4, '0'),
        batch_id: batchIds[batchIdx],
        total_steps: 200,
        current_step: i < 45 ? currentSteps[batchIdx] : Math.floor(Math.random() * 180 + 20),
        status: status,
        predicted_yield: i < 45 ? predictedYields[batchIdx] : (75 + Math.random() * 15),
        created_at: new Date("2026-06-01T08:00:00Z"),
        updated_at: new Date(),
    };
    wafers.push(wafer);
}

db.wafers.insertMany(wafers);

print("MongoDB initialization completed.");
print("Inserted " + processSteps.length + " process steps.");
print("Inserted " + wafers.length + " wafers.");
