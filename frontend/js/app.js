(function () {
    let waferCanvas = null;
    let chartManager = null;
    let currentDefects = [];
    let allWafers = [];

    function init() {
        waferCanvas = new WaferCanvas('wafer-canvas');
        chartManager = new ChartManager();

        waferCanvas.onDefectClick = onDefectClick;

        setupTabs();
        setupEventListeners();
        loadInitialData();
    }

    function setupTabs() {
        document.querySelectorAll('.tab-btn').forEach(btn => {
            btn.addEventListener('click', () => {
                document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
                document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
                btn.classList.add('active');
                const tabId = btn.dataset.tab;
                document.getElementById(`panel-${tabId}`).classList.add('active');

                if (tabId === 'trend') loadTrendData();
                if (tabId === 'ranking') loadRankingData();
                if (tabId === 'alerts') loadAlerts();
            });
        });
    }

    function setupEventListeners() {
        document.getElementById('wafer-select').addEventListener('change', onWaferSelect);
        document.getElementById('step-filter').addEventListener('change', onFilterChange);
        document.getElementById('defect-type-filter').addEventListener('change', onFilterChange);
        document.getElementById('heatmap-toggle').addEventListener('change', onHeatmapToggle);
        document.getElementById('btn-predict-yield').addEventListener('click', onPredictYield);
        document.getElementById('close-detail-panel').addEventListener('click', () => {
            document.getElementById('defect-detail-panel').style.display = 'none';
            waferCanvas.selectedDefect = null;
            waferCanvas.draw();
        });
        document.getElementById('btn-analyze-root-cause').addEventListener('click', onAnalyzeRootCause);
    }

    async function loadInitialData() {
        try {
            await loadDashboardSummary();
            await loadWaferList();
        } catch (e) {
            console.error('Failed to load initial data:', e);
            showToast('连接后端失败，请确保服务已启动', 'error');
        }
    }

    async function loadDashboardSummary() {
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

    async function loadWaferList() {
        try {
            const resp = await fetch('/api/defects/wafer/list');
            if (resp.ok) {
                allWafers = await resp.json();
            } else {
                allWafers = [];
            }
        } catch (e) {
            allWafers = [];
        }

        const select = document.getElementById('wafer-select');
        select.innerHTML = '<option value="">请选择晶圆...</option>';

        for (const w of allWafers) {
            const opt = document.createElement('option');
            opt.value = w.wafer_id;
            const statusTag = w.status === 'risk' ? ' [风险]' : '';
            opt.textContent = `${w.wafer_id}${statusTag}`;
            select.appendChild(opt);
        }

        if (allWafers.length > 0) {
            select.value = allWafers[0].wafer_id;
            await onWaferSelect();
        }
    }

    async function onWaferSelect() {
        const waferId = document.getElementById('wafer-select').value;
        if (!waferId) {
            document.getElementById('btn-predict-yield').disabled = true;
            return;
        }

        document.getElementById('btn-predict-yield').disabled = false;

        await loadDefects(waferId);
        await loadHeatmap(waferId);
        await loadStepFilter(waferId);
    }

    async function loadDefects(waferId) {
        const stepId = document.getElementById('step-filter').value;
        const defectType = document.getElementById('defect-type-filter').value;

        try {
            currentDefects = await ApiClient.getDefects(waferId, stepId, defectType);
            waferCanvas.setDefects(currentDefects);
            updateDefectStats(currentDefects);
        } catch (e) {
            console.error('Failed to load defects:', e);
            showToast('加载缺陷数据失败', 'error');
        }
    }

    async function loadHeatmap(waferId) {
        try {
            const data = await ApiClient.getHeatmap(waferId, 30);
            waferCanvas.setHeatmap(data);
        } catch (e) {
            console.error('Failed to load heatmap:', e);
        }
    }

    async function loadStepFilter(waferId) {
        const steps = [...new Set(currentDefects.map(d => d.step_id))].sort();
        const select = document.getElementById('step-filter');
        const current = select.value;
        select.innerHTML = '<option value="">全部工序</option>';
        for (const s of steps) {
            const opt = document.createElement('option');
            opt.value = s;
            opt.textContent = s;
            select.appendChild(opt);
        }
        select.value = current;

        const rcSelect = document.getElementById('rc-step-select');
        rcSelect.innerHTML = '<option value="">请选择工序...</option>';
        for (const s of steps) {
            const opt = document.createElement('option');
            opt.value = s;
            opt.textContent = s;
            rcSelect.appendChild(opt);
        }
    }

    function updateDefectStats(defects) {
        const container = document.getElementById('wafer-defect-stats');
        if (!defects || defects.length === 0) {
            container.innerHTML = '<p>无缺陷数据</p>';
            return;
        }

        const particleCount = defects.filter(d => d.defect_type === 'particle').length;
        const scratchCount = defects.filter(d => d.defect_type === 'scratch').length;
        const patternCount = defects.filter(d => d.defect_type === 'pattern').length;
        const avgSeverity = (defects.reduce((s, d) => s + (d.severity || 1), 0) / defects.length).toFixed(2);

        container.innerHTML = `
            <div class="stat-row"><span class="label">总缺陷数</span><span class="value">${defects.length}</span></div>
            <div class="stat-row"><span class="label" style="color:#ef5350">颗粒</span><span class="value">${particleCount}</span></div>
            <div class="stat-row"><span class="label" style="color:#42a5f5">划痕</span><span class="value">${scratchCount}</span></div>
            <div class="stat-row"><span class="label" style="color:#ffca28">图案缺陷</span><span class="value">${patternCount}</span></div>
            <div class="stat-row"><span class="label">平均严重度</span><span class="value">${avgSeverity}</span></div>
        `;
    }

    async function onFilterChange() {
        const waferId = document.getElementById('wafer-select').value;
        if (waferId) await loadDefects(waferId);
    }

    function onHeatmapToggle() {
        const show = document.getElementById('heatmap-toggle').checked;
        waferCanvas.setShowHeatmap(show);
    }

    async function onPredictYield() {
        const waferId = document.getElementById('wafer-select').value;
        if (!waferId) return;

        const btn = document.getElementById('btn-predict-yield');
        btn.disabled = true;
        btn.textContent = '预测中...';

        try {
            const result = await ApiClient.predictYield(waferId);
            const yieldDiv = document.getElementById('yield-result');
            yieldDiv.classList.add('show');

            const y = result.predicted_yield;
            let cls = 'good';
            let label = '正常';
            if (y < 85) { cls = 'critical'; label = '严重风险'; }
            else if (y < 90) { cls = 'risk'; label = '风险批次'; }

            yieldDiv.className = `yield-result show ${cls}`;
            yieldDiv.innerHTML = `
                <strong>预测良率: ${y.toFixed(1)}%</strong><br>
                状态: ${label}<br>
                ${result.is_risk ? '<span style="font-size:11px">已自动标记为风险批次</span>' : ''}
            `;

            await loadDashboardSummary();
        } catch (e) {
            showToast('良率预测失败: ' + e.message, 'error');
        } finally {
            btn.disabled = false;
            btn.textContent = '预测良率';
        }
    }

    async function onDefectClick(defect) {
        const panel = document.getElementById('defect-detail-panel');
        panel.style.display = 'block';

        document.getElementById('detail-defect-id').textContent = defect.defect_id;
        document.getElementById('detail-defect-type').textContent = {
            particle: '颗粒 (Particle)',
            scratch: '划痕 (Scratch)',
            pattern: '图案缺陷 (Pattern)',
        }[defect.defect_type] || defect.defect_type;
        document.getElementById('detail-coords').textContent = `(${defect.x.toFixed(1)}, ${defect.y.toFixed(1)})`;
        document.getElementById('detail-severity').textContent = (defect.severity || 1).toFixed(2);
        document.getElementById('detail-step').textContent = defect.step_id;
        document.getElementById('detail-timestamp').textContent =
            defect.timestamp ? new Date(defect.timestamp).toLocaleString('zh-CN') : '--';

        try {
            const semData = await ApiClient.getSemImage(defect.defect_id);
            const img = document.getElementById('sem-image');
            img.src = semData.sem_image_url;
            img.style.display = 'block';
        } catch (e) {
            document.getElementById('sem-image').style.display = 'none';
        }

        try {
            const detail = await ApiClient.getDefectDetail(defect.defect_id);
            if (detail.process_trace && detail.process_trace.length > 0) {
                const traceList = document.getElementById('trace-list');
                traceList.innerHTML = detail.process_trace.map(t => `
                    <div class="trace-item">
                        <div class="trace-step">${t.step_name || t.step_id} - ${t.equipment_id || ''}</div>
                        <div class="trace-counts">
                            颗粒:${t.defect_counts.particle} 划痕:${t.defect_counts.scratch} 图案:${t.defect_counts.pattern} 总计:${t.total_defects}
                        </div>
                    </div>
                `).join('');
            }
        } catch (e) {
            console.error('Failed to load defect detail:', e);
        }
    }

    async function loadTrendData() {
        try {
            await chartManager.renderDefectTrend(30);
        } catch (e) {
            showToast('加载趋势数据失败', 'error');
        }
    }

    async function loadRankingData() {
        try {
            await chartManager.renderStepYieldRanking();
            await chartManager.renderEquipmentAnomaly();
        } catch (e) {
            showToast('加载排行数据失败', 'error');
        }
    }

    async function loadAlerts() {
        try {
            const alerts = await ApiClient.getAlerts();
            renderAlertTable(alerts);

            const stats = await ApiClient.getAlertStats();
            const l1Active = stats['level_1_active'] || 0;
            const l2Active = stats['level_2_active'] || 0;
            document.getElementById('alert-level1-count').textContent = l1Active;
            document.getElementById('alert-level2-count').textContent = l2Active;
        } catch (e) {
            showToast('加载告警数据失败', 'error');
        }
    }

    function renderAlertTable(alerts) {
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
                    ${a.status === 'active' ? `<button class="btn btn-sm btn-ack" onclick="ackAlert('${a.alert_id}')">确认</button>` : ''}
                    ${a.status === 'acknowledged' ? `<button class="btn btn-sm btn-resolve" onclick="resolveAlert('${a.alert_id}')">解决</button>` : ''}
                </td>
            </tr>
        `).join('');
    }

    window.ackAlert = async function (alertId) {
        try {
            await ApiClient.acknowledgeAlert(alertId);
            showToast('告警已确认', 'success');
            await loadAlerts();
        } catch (e) {
            showToast('操作失败', 'error');
        }
    };

    window.resolveAlert = async function (alertId) {
        try {
            await ApiClient.resolveAlert(alertId);
            showToast('告警已解决', 'success');
            await loadAlerts();
        } catch (e) {
            showToast('操作失败', 'error');
        }
    };

    async function onAnalyzeRootCause() {
        const stepId = document.getElementById('rc-step-select').value;
        if (!stepId) {
            showToast('请选择工序', 'warning');
            return;
        }

        const timeWindow = parseInt(document.getElementById('rc-time-window').value) || 24;
        const btn = document.getElementById('btn-analyze-root-cause');
        btn.disabled = true;
        btn.textContent = '分析中...';

        try {
            const result = await ApiClient.analyzeRootCause(stepId, timeWindow);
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

            showToast('根因分析完成', 'success');
        } catch (e) {
            showToast('根因分析失败: ' + e.message, 'error');
        } finally {
            btn.disabled = false;
            btn.textContent = '执行根因分析';
        }
    }

    function showToast(message, type = 'info') {
        const container = document.getElementById('toast-container');
        const toast = document.createElement('div');
        toast.className = `toast ${type}`;
        toast.textContent = message;
        container.appendChild(toast);
        setTimeout(() => {
            toast.style.opacity = '0';
            toast.style.transition = 'opacity 0.3s';
            setTimeout(() => toast.remove(), 300);
        }, 3000);
    }

    window.showToast = showToast;

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', init);
    } else {
        init();
    }
})();
