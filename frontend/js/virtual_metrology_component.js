class VirtualMetrologyComponent {
    constructor() {
        this.charts = {};
        this.wafers = [];
    }

    async loadWafers() {
        try {
            this.wafers = await ApiClient.getWafers();
            const selects = ['vm-wafer-select', 'spc-step-select'];
            for (const id of selects) {
                const sel = document.getElementById(id);
                if (!sel) continue;
                sel.innerHTML = '<option value="">请选择...</option>';
            }
            const vmSel = document.getElementById('vm-wafer-select');
            for (const w of this.wafers) {
                const opt = document.createElement('option');
                opt.value = w.wafer_id;
                opt.textContent = w.wafer_id;
                vmSel.appendChild(opt);
            }
        } catch (e) {
            window.showToast('加载晶圆列表失败', 'error');
        }
    }

    async onWaferSelect() {
        const waferId = document.getElementById('vm-wafer-select').value;
        if (!waferId) {
            document.getElementById('btn-vm-predict').disabled = true;
            return;
        }
        try {
            const defects = await ApiClient.getDefects(waferId);
            const steps = [...new Set(defects.map(d => d.step_id))].sort();
            const stepSel = document.getElementById('vm-step-select');
            stepSel.innerHTML = '<option value="">请选择工序...</option>';
            for (const s of steps) {
                const opt = document.createElement('option');
                opt.value = s;
                opt.textContent = s;
                stepSel.appendChild(opt);
            }

            const spcSel = document.getElementById('spc-step-select');
            const currentSpc = spcSel.value;
            spcSel.innerHTML = '<option value="">请选择...</option>';
            for (const s of steps) {
                const opt = document.createElement('option');
                opt.value = s;
                opt.textContent = s;
                spcSel.appendChild(opt);
            }
            spcSel.value = currentSpc;

            document.getElementById('btn-vm-predict').disabled = false;
        } catch (e) {
            window.showToast('加载缺陷失败', 'error');
        }
    }

    async predict() {
        const waferId = document.getElementById('vm-wafer-select').value;
        const stepId = document.getElementById('vm-step-select').value;
        if (!waferId || !stepId) { window.showToast('请选择晶圆和工序', 'warning'); return; }

        const btn = document.getElementById('btn-vm-predict');
        btn.disabled = true;
        btn.textContent = '预测中...';

        try {
            const result = await ApiClient.predictVirtualMetrology(waferId, stepId);
            document.getElementById('vm-result-section').style.display = 'block';
            document.getElementById('vm-film-thickness').textContent = result.predicted_film_thickness ? result.predicted_film_thickness.toFixed(2) + ' nm' : '--';
            document.getElementById('vm-cd').textContent = result.predicted_cd ? result.predicted_cd.toFixed(2) + ' nm' : '--';
            document.getElementById('vm-model-used').textContent = result.model_used || '--';
            document.getElementById('vm-confidence').textContent = result.confidence ? (result.confidence * 100).toFixed(1) + '%' : '--';
            window.showToast('虚拟量测完成', 'success');
        } catch (e) {
            window.showToast('预测失败: ' + e.message, 'error');
        } finally {
            btn.disabled = false;
            btn.textContent = '执行虚拟量测';
        }
    }

    async detectDrift() {
        try {
            const result = await ApiClient.detectConceptDrift();
            const div = document.getElementById('vm-drift-result');
            if (div) {
                div.style.display = 'block';
                const filmStatus = result.film_drift === 'stable' ? '稳定' :
                    result.film_drift === 'drift_detected' ? '检测到漂移' : '已重训练';
                const cdStatus = result.cd_drift === 'stable' ? '稳定' :
                    result.cd_drift === 'drift_detected' ? '检测到漂移' : '已重训练';
                div.innerHTML = `
                    <div class="stat-row"><span class="label">膜厚状态</span><span class="value ${result.film_drift !== 'stable' ? 'rc-highlight' : ''}">${filmStatus}</span></div>
                    <div class="stat-row"><span class="label">CD状态</span><span class="value ${result.cd_drift !== 'stable' ? 'rc-highlight' : ''}">${cdStatus}</span></div>
                    <div class="stat-row"><span class="label">检查样本</span><span class="value">${result.samples_checked}</span></div>
                    <div class="stat-row"><span class="label">重训练</span><span class="value">${result.retrain_triggered ? '是' : '否'}</span></div>
                `;
            }
            window.showToast('漂移检测完成', 'success');
        } catch (e) {
            window.showToast('漂移检测失败: ' + e.message, 'error');
        }
    }

    async loadSPCChart(metric = 'film_thickness') {
        const stepId = document.getElementById('spc-step-select').value;
        if (!stepId) { window.showToast('请选择工序', 'warning'); return; }

        try {
            const data = await ApiClient.getSPCChart(stepId, metric);
            this.renderSPCChart(data, metric);
        } catch (e) {
            window.showToast('加载SPC图表失败', 'error');
        }
    }

    renderSPCChart(data, metric) {
        const canvasId = metric === 'film_thickness' ? 'spc-film-chart' : 'spc-cd-chart';
        const ctx = document.getElementById(canvasId);
        if (!ctx) return;

        const chartKey = `spc_${metric}`;
        if (this.charts[chartKey]) this.charts[chartKey].destroy();

        const metricLabel = metric === 'film_thickness' ? '膜厚 (nm)' : '关键尺寸 (nm)';
        const predicted = data.data_points.filter(d => d.is_predicted);
        const actual = data.data_points.filter(d => !d.is_predicted);

        const allLabels = data.data_points.map((d, i) => {
            const ts = new Date(d.timestamp);
            return ts.toLocaleTimeString('zh-CN', { hour: '2-digit', minute: '2-digit' });
        });

        const datasets = [
            {
                label: 'UCL',
                data: data.data_points.map(() => data.ucl),
                borderColor: '#ef5350',
                borderDash: [5, 5],
                borderWidth: 1,
                pointRadius: 0,
                fill: false,
            },
            {
                label: 'CL',
                data: data.data_points.map(() => data.cl),
                borderColor: '#66bb6a',
                borderDash: [3, 3],
                borderWidth: 1,
                pointRadius: 0,
                fill: false,
            },
            {
                label: 'LCL',
                data: data.data_points.map(() => data.lcl),
                borderColor: '#ef5350',
                borderDash: [5, 5],
                borderWidth: 1,
                pointRadius: 0,
                fill: false,
            },
            {
                label: '预测值',
                data: data.data_points.map(d => d.is_predicted ? d.value : null),
                borderColor: '#42a5f5',
                backgroundColor: 'rgba(66, 165, 245, 0.6)',
                borderWidth: 2,
                pointRadius: 4,
                pointStyle: 'triangle',
                spanGaps: false,
            },
            {
                label: '实测值',
                data: data.data_points.map(d => !d.is_predicted ? d.value : null),
                borderColor: '#26c6da',
                backgroundColor: 'rgba(38, 198, 218, 0.8)',
                borderWidth: 2,
                pointRadius: 5,
                pointStyle: 'circle',
                spanGaps: false,
            },
        ];

        this.charts[chartKey] = new Chart(ctx, {
            type: 'line',
            data: { labels: allLabels, datasets },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { labels: { color: '#9fa8da', font: { size: 10 } } },
                    tooltip: { mode: 'index', intersect: false },
                },
                scales: {
                    x: { ticks: { color: '#5c6bc0', font: { size: 9 } }, grid: { color: 'rgba(42, 48, 112, 0.5)' } },
                    y: {
                        title: { display: true, text: metricLabel, color: '#9fa8da' },
                        ticks: { color: '#5c6bc0', font: { size: 10 } },
                        grid: { color: 'rgba(42, 48, 112, 0.5)' },
                    },
                },
            },
        });
    }
}

window.VirtualMetrologyComponent = VirtualMetrologyComponent;
