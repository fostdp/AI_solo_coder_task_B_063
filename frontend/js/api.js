const API_BASE = '';

class ApiClient {
    static async get(url, params = {}) {
        const query = new URLSearchParams(params).toString();
        const fullUrl = `${API_BASE}${url}${query ? '?' + query : ''}`;
        const resp = await fetch(fullUrl);
        if (!resp.ok) throw new Error(`API Error: ${resp.status} ${resp.statusText}`);
        return resp.json();
    }

    static async post(url, body = {}) {
        const resp = await fetch(`${API_BASE}${url}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
        });
        if (!resp.ok) throw new Error(`API Error: ${resp.status} ${resp.statusText}`);
        return resp.json();
    }

    static async put(url, body = {}) {
        const resp = await fetch(`${API_BASE}${url}`, {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
        });
        if (!resp.ok) throw new Error(`API Error: ${resp.status} ${resp.statusText}`);
        return resp.json();
    }

    static async getWafers() {
        return this.get('/api/defects/wafer/list');
    }

    static async initWafer(wafer) {
        return this.post('/api/defects/wafer/init', wafer);
    }

    static async getDefects(waferId, stepId = '', defectType = '') {
        const params = {};
        if (stepId) params.step_id = stepId;
        if (defectType) params.defect_type = defectType;
        return this.get(`/api/defects/wafer/${waferId}/defects`, params);
    }

    static async getDefectDetail(defectId) {
        return this.get(`/api/defects/${defectId}`);
    }

    static async getSemImage(defectId) {
        return this.get(`/api/defects/${defectId}/sem-image`);
    }

    static async getHeatmap(waferId, gridSize = 20) {
        return this.get(`/api/defects/wafer/${waferId}/heatmap`, { grid_size: gridSize });
    }

    static async predictYield(waferId) {
        return this.post('/api/yield/predict', { wafer_id: waferId });
    }

    static async getYieldHistory(waferId) {
        return this.get(`/api/yield/history/${waferId}`);
    }

    static async getRiskBatches() {
        return this.get('/api/yield/risk-batches');
    }

    static async analyzeRootCause(stepId, timeWindowHours = 24) {
        return this.post('/api/root-cause/analyze', {
            step_id: stepId,
            time_window_hours: timeWindowHours,
        });
    }

    static async getAlerts(level = null, status = null) {
        const params = {};
        if (level !== null) params.level = level;
        if (status) params.status = status;
        return this.get('/api/alerts', params);
    }

    static async acknowledgeAlert(alertId) {
        return this.put(`/api/alerts/${alertId}/acknowledge`);
    }

    static async resolveAlert(alertId) {
        return this.put(`/api/alerts/${alertId}/resolve`);
    }

    static async getAlertStats() {
        return this.get('/api/alerts/stats');
    }

    static async getDefectTrend(days = 30) {
        return this.get('/api/dashboard/defect-trend', { days });
    }

    static async getStepYieldRanking(limit = 20) {
        return this.get('/api/dashboard/step-yield-ranking', { limit });
    }

    static async getEquipmentAnomalyRanking(limit = 20) {
        return this.get('/api/dashboard/equipment-anomaly-ranking', { limit });
    }

    static async getDashboardSummary() {
        return this.get('/api/dashboard/summary');
    }

    static async classifyDefect(defectId) {
        return this.post('/api/classifier/classify', { defect_id: defectId });
    }

    static async classifyDefectSubtype(defectId) {
        return this.post('/api/classifier/classify-subtype', { defect_id: defectId });
    }

    static async getClassifierStats() {
        return this.get('/api/classifier/stats');
    }

    static async submitClassificationFeedback(defectId, correctType, correctSubtype = null) {
        const body = { defect_id: defectId, correct_type: correctType };
        if (correctSubtype) body.correct_subtype = correctSubtype;
        return this.post('/api/classifier/feedback', body);
    }

    static async triggerIncrementalLearn() {
        return this.post('/api/classifier/incremental-learn', {});
    }

    static async getFeedbackStats() {
        return this.get('/api/classifier/feedback-stats');
    }

    static async predictVirtualMetrology(waferId, stepId) {
        return this.post('/api/virtual-metrology/predict', { wafer_id: waferId, step_id: stepId });
    }

    static async getSPCChart(stepId, metric = 'film_thickness', hours = 72) {
        return this.get(`/api/virtual-metrology/spc-chart/${stepId}`, { metric, hours });
    }

    static async getVMHistory(waferId) {
        return this.get(`/api/virtual-metrology/history/${waferId}`);
    }

    static async detectConceptDrift() {
        return this.get('/api/virtual-metrology/drift-detect');
    }

    static async getDriftInfo() {
        return this.get('/api/virtual-metrology/drift-info');
    }

    static async detectHotspots(waferId) {
        return this.post('/api/hotspot/detect', { wafer_id: waferId });
    }

    static async getHotspotHistory(waferId) {
        return this.get(`/api/hotspot/history/${waferId}`);
    }

    static async getLayoutStats() {
        return this.get('/api/hotspot/layout-stats');
    }

    static async createMaterialBatch(batch) {
        return this.post('/api/material/batches', batch);
    }

    static async listMaterialBatches(materialType = null) {
        return this.get('/api/material/batches', { material_type: materialType });
    }

    static async bindMaterial(waferId, materialType, materialBatchId) {
        return this.post('/api/material/bind', {
            wafer_id: waferId,
            material_type: materialType,
            material_batch_id: materialBatchId,
        });
    }

    static async getWaferMaterials(waferId) {
        return this.get(`/api/material/wafer/${waferId}`);
    }

    static async analyzeMaterialTrace(body) {
        return this.post('/api/material/analyze', body);
    }

    static async getTraceChain(waferId) {
        return this.get(`/api/material/trace-chain/${waferId}`);
    }

    static async generateDemoMaterialBindings() {
        return this.post('/api/material/demo-bindings');
    }

    static async getONNXStats() {
        return this.get('/api/classifier/onnx-stats');
    }

    static async getVMModelVersions() {
        return this.get('/api/virtual-metrology/model-versions');
    }

    static async registerVMModel(modelName = 'vm_film_thickness') {
        return this.post(`/api/virtual-metrology/register-model?model_name=${encodeURIComponent(modelName)}`);
    }
}

window.ApiClient = ApiClient;
