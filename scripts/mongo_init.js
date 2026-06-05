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
db.wafers.createIndex({ status: 1, predicted_yield: 1 });
db.wafers.createIndex({ created_at: -1 });

db.defects.createIndex({ wafer_id: 1 });
db.defects.createIndex({ step_id: 1 });
db.defects.createIndex({ defect_type: 1 });
db.defects.createIndex({ timestamp: -1 });
db.defects.createIndex({ wafer_id: 1, step_id: 1 });
db.defects.createIndex({ wafer_id: 1, defect_type: 1 });
db.defects.createIndex({ step_id: 1, timestamp: -1 });

db.process_steps.createIndex({ step_id: 1 }, { unique: true });
db.process_steps.createIndex({ equipment_id: 1 });
db.process_steps.createIndex({ process_type: 1 });

db.alerts.createIndex({ level: 1 });
db.alerts.createIndex({ timestamp: -1 });
db.alerts.createIndex({ status: 1 });
db.alerts.createIndex({ status: 1, level: 1 });
db.alerts.createIndex({ step_id: 1, status: 1 });

db.yield_predictions.createIndex({ wafer_id: 1 });
db.yield_predictions.createIndex({ timestamp: -1 });
db.yield_predictions.createIndex({ wafer_id: 1, timestamp: -1 });
db.yield_predictions.createIndex({ is_risk: 1 });

db.root_cause_analyses.createIndex({ step_id: 1 });
db.root_cause_analyses.createIndex({ timestamp: -1 });
db.root_cause_analyses.createIndex({ step_id: 1, timestamp: -1 });

db.daily_stats.createIndex({ date: 1 });
db.daily_stats.createIndex({ step_id: 1 });
db.daily_stats.createIndex({ date: 1, step_id: 1 }, { unique: true });

try {
    sh.enableSharding('wafer_defect_db');
} catch (e) {
    print('Sharding not available (standalone mongod), skipping shard key configuration');
}

try {
    sh.shardCollection('wafer_defect_db.defects', { wafer_id: 1, step_id: 1 });
    print('Sharded defects collection on { wafer_id: 1, step_id: 1 }');
} catch (e) {
    print('defects shard key skipped: ' + e.message);
}

try {
    sh.shardCollection('wafer_defect_db.wafers', { wafer_id: 1 });
    print('Sharded wafers collection on { wafer_id: 1 }');
} catch (e) {
    print('wafers shard key skipped: ' + e.message);
}

try {
    sh.shardCollection('wafer_defect_db.yield_predictions', { wafer_id: 1, timestamp: 1 });
    print('Sharded yield_predictions collection on { wafer_id: 1, timestamp: 1 }');
} catch (e) {
    print('yield_predictions shard key skipped: ' + e.message);
}

try {
    sh.shardCollection('wafer_defect_db.alerts', { level: 1, timestamp: 1 });
    print('Sharded alerts collection on { level: 1, timestamp: 1 }');
} catch (e) {
    print('alerts shard key skipped: ' + e.message);
}

var processTypes = ['lithography', 'etching', 'deposition', 'cmp', 'implant', 'annealing', 'cleaning', 'inspection'];
var typeCounts = {lithography: 30, etching: 30, deposition: 30, cmp: 20, implant: 20, annealing: 15, cleaning: 25, inspection: 30};
var typeProfiles = {
    lithography: {particle: 0.3, scratch: 0.2, pattern: 0.5},
    etching: {particle: 0.5, scratch: 0.3, pattern: 0.2},
    deposition: {particle: 0.6, scratch: 0.2, pattern: 0.2},
    cmp: {particle: 0.3, scratch: 0.5, pattern: 0.2},
    implant: {particle: 0.5, scratch: 0.2, pattern: 0.3},
    annealing: {particle: 0.6, scratch: 0.2, pattern: 0.2},
    cleaning: {particle: 0.8, scratch: 0.1, pattern: 0.1},
    inspection: {particle: 0.3, scratch: 0.3, pattern: 0.4}
};
var typeEquipments = {
    lithography: ['ASML NXT', 'ASML Twinscan', 'Nikon NSR'],
    etching: ['LAM Flex', 'LAM Kiyo', 'TEL Tactras'],
    deposition: ['AMAT Endura', 'AMAT Centura', 'Novellus Sequel'],
    cmp: ['AMAT Reflexion', 'Ebara F-REX', 'CMP Fujikoshi'],
    implant: ['AMAT VIISta', 'Axcelis Purion', 'Nissin Exceed'],
    annealing: ['AMAT Vantage', 'Mattson Aspen', 'Kokusai'],
    cleaning: ['DNS SU', 'SEMES OMNI', 'KCLEAN'],
    inspection: ['KLA eDR', 'KLA 2925', 'Hitachi LS']
};
var typeNames = {
    lithography: '光刻', etching: '刻蚀', deposition: '沉积', cmp: 'CMP',
    implant: '离子注入', annealing: '退火', cleaning: '清洗', inspection: '检测'
};

var steps = [];
var stepIdx = 0;
for (var t = 0; t < processTypes.length; t++) {
    var ptype = processTypes[t];
    var count = typeCounts[ptype];
    for (var i = 0; i < count; i++) {
        stepIdx++;
        var sid = 'STEP-' + String(stepIdx).padStart(3, '0');
        var equipIdx = i % 3;
        var eqId = 'EQ-' + ptype.substring(0,4).toUpperCase() + '-' + String(equipIdx + 1).padStart(2, '0');
        steps.push({
            step_id: sid,
            step_name: typeNames[ptype] + (t * 100 + i + 1),
            equipment_id: eqId,
            equipment_name: typeEquipments[ptype][equipIdx],
            baseline_defect_rate: 0.002 + Math.random() * 0.012,
            process_type: ptype,
            defect_profile: typeProfiles[ptype]
        });
    }
}

db.process_steps.insertMany(steps);

var batchIds = ['BATCH-2026-0601', 'BATCH-2026-0602', 'BATCH-2026-0603', 'BATCH-2026-0604', 'BATCH-2026-0605'];
var wafers = [];
for (var i = 0; i < 50; i++) {
    var batchIdx = i % batchIds.length;
    var status = i < 40 ? 'in_process' : (i < 45 ? 'completed' : 'risk');
    wafers.push({
        wafer_id: 'WF-' + String(i + 1).padStart(4, '0'),
        batch_id: batchIds[batchIdx],
        total_steps: 200,
        current_step: Math.floor(Math.random() * 180) + 20,
        status: status,
        predicted_yield: status === 'risk' ? 75 + Math.random() * 15 : null,
        created_at: new Date('2026-06-01T08:00:00Z'),
        updated_at: new Date()
    });
}
db.wafers.insertMany(wafers);

print('MongoDB initialization completed.');
print('Inserted ' + steps.length + ' process steps (200 process flow).');
print('Inserted ' + wafers.length + ' demo wafers.');
