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
}

window.ApiClient = ApiClient;
