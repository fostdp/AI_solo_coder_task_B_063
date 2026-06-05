class ProcessAnalysisComponent {
    constructor() {
        this.chartManager = new ChartManager();
    }

    async loadDefectTrend() {
        try {
            await this.chartManager.renderDefectTrend(30);
        } catch (e) {
            window.showToast('加载趋势数据失败', 'error');
        }
    }

    async loadRankingData() {
        try {
            await this.chartManager.renderStepYieldRanking();
            await this.chartManager.renderEquipmentAnomaly();
        } catch (e) {
            window.showToast('加载排行数据失败', 'error');
        }
    }

    async loadAlerts() {
        try {
            const alerts = await ApiClient.getAlerts();
            this.renderAlertTable(alerts);

            const stats = await ApiClient.getAlertStats();
            const l1Active = stats['level_1_active'] || 0;
            const l2Active = stats['level_2_active'] || 0;
            document.getElementById('alert-level1-count').textContent = l1Active;
            document.getElementById('alert-level2-count').textContent = l2Active;
        } catch (e) {
            window.showToast('加载告警数据失败', 'error');
        }
    }

    renderAlertTable(alerts) {
        const tbody = document.getElementById('alert-table-body');
        tbody.innerHTML = alerts.map(a => `
            <tr>
                <td><span class="alert-badge level${a.level}">${a.level === 1 ? '一级' : '二级'}</span></td>
                <td>${a.message}</td>
                <td>${a.wafer_id || '--'}</td>
                <td>${a.step_id || '--'}</td>
                <td>${new Date(a.timestamp).toLocaleString('zh-CN')}</td>
                <td><span class="alert-badge ${a.status}">${a.status === 'active' ? '活跃' : a.status === 'acknowledged' ? '已确认' : '已解决'}</span></td>
                <td>
                    ${a.status === 'active' ? `<button class="btn btn-sm btn-ack" onclick="processAnalysis.ackAlert('${a.alert_id}')">确认</button>` : ''}
                    ${a.status === 'acknowledged' ? `<button class="btn btn-sm btn-resolve" onclick="processAnalysis.resolveAlert('${a.alert_id}')">解决</button>` : ''}
                </td>
            </tr>
        `).join('');
    }

    async ackAlert(alertId) {
        try {
            await ApiClient.acknowledgeAlert(alertId);
            window.showToast('告警已确认', 'success');
            await this.loadAlerts();
        } catch (e) {
            window.showToast('操作失败', 'error');
        }
    }

    async resolveAlert(alertId) {
        try {
            await ApiClient.resolveAlert(alertId);
            window.showToast('告警已解决', 'success');
            await this.loadAlerts();
        } catch (e) {
            window.showToast('操作失败', 'error');
        }
    }

    async analyzeRootCause() {
        const stepId = document.getElementById('rc-step-select').value;
        if (!stepId) {
            window.showToast('请选择工序', 'warning');
            return;
        }

        const timeWindow = parseInt(document.getElementById('rc-time-window').value) || 24;
        const btn = document.getElementById('btn-analyze-root-cause');
        btn.disabled = true;
        btn.textContent = '分析中...';

        try {
            const result = await ApiClient.analyzeRootCause(stepId, timeWindow);
            this.renderRootCauseResult(result);
            window.showToast('根因分析完成', 'success');
        } catch (e) {
            window.showToast('根因分析失败: ' + e.message, 'error');
        } finally {
            btn.disabled = false;
            btn.textContent = '执行根因分析';
        }
    }

    renderRootCauseResult(result) {
        const resultDiv = document.getElementById('root-cause-result');
        resultDiv.style.display = 'grid';

        document.getElementById('rc-pattern').textContent = {
            random: '随机分布',
            repeating: '重复性模式',
            clustered: '簇状聚集',
            none: '无缺陷',
        }[result.pattern_type] || result.pattern_type;

        document.getElementById('rc-pattern-desc').textContent =
            result.details?.pattern_description || '--';
        document.getElementById('rc-root-equipment').textContent =
            result.root_equipment || '--';
        document.getElementById('rc-confidence').textContent =
            (result.confidence * 100).toFixed(1) + '%';

        const paramsDiv = document.getElementById('rc-param-suggestions');
        if (result.root_params) {
            paramsDiv.innerHTML = Object.entries(result.root_params).map(([k, v]) => `
                <div class="rc-param-item">
                    <span class="param-name">${k}</span>: <span class="param-action">${v}</span>
                </div>
            `).join('');
        } else {
            paramsDiv.innerHTML = '<p style="color:#5c6bc0;font-size:12px">无参数建议</p>';
        }

        const spatialDiv = document.getElementById('rc-spatial-stats');
        spatialDiv.innerHTML = '';

        if (result.details?.spatial_stats) {
            const s = result.details.spatial_stats;
            spatialDiv.innerHTML = `
                <div class="rc-field"><span class="rc-label">中心坐标</span><span class="rc-value">(${s.center_x}, ${s.center_y})</span></div>
                <div class="rc-field"><span class="rc-label">分布半径</span><span class="rc-value">${s.spread_radius}</span></div>
                <div class="rc-field"><span class="rc-label">最大距离</span><span class="rc-value">${s.max_distance}</span></div>
            `;
        }

        if (result.details?.type_distribution) {
            const t = result.details.type_distribution;
            spatialDiv.innerHTML += `
                <div class="rc-field"><span class="rc-label">颗粒数</span><span class="rc-value" style="color:#ef5350">${t.particle || 0}</span></div>
                <div class="rc-field"><span class="rc-label">划痕数</span><span class="rc-value" style="color:#42a5f5">${t.scratch || 0}</span></div>
                <div class="rc-field"><span class="rc-label">图案缺陷</span><span class="rc-value" style="color:#ffca28">${t.pattern || 0}</span></div>
            `;
        }
    }

    async loadDashboardSummary() {
        try {
            const summary = await ApiClient.getDashboardSummary();
            document.getElementById('stat-total-wafers').textContent = summary.total_wafers || 0;
            document.getElementById('stat-risk-wafers').textContent = summary.risk_wafers || 0;
            document.getElementById('stat-active-alerts').textContent = summary.active_alerts || 0;
            document.getElementById('stat-avg-yield').textContent =
                summary.avg_yield != null ? summary.avg_yield + '%' : '--';
        } catch (e) {
            console.error('Failed to load summary:', e);
        }
    }

    destroyCharts() {
        this.chartManager.destroyAll();
    }
}

window.ProcessAnalysisComponent = ProcessAnalysisComponent;
