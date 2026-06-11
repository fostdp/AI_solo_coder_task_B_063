class MaterialTraceComponent {
    constructor() {}

    async analyze() {
        const scope = document.getElementById('mat-scope-select').value;
        const timeWindow = parseInt(document.getElementById('mat-time-window').value) || 168;

        const btn = document.getElementById('btn-analyze-material');
        btn.disabled = true;
        btn.textContent = '分析中...';

        try {
            let body = { time_window_hours: timeWindow };
            if (scope === 'batch') {
                const batchId = document.getElementById('mat-batch-input').value.trim();
                if (!batchId) { window.showToast('请输入批次ID', 'warning'); return; }
                body.batch_id = batchId;
            }

            const result = await ApiClient.analyzeMaterialTrace(body);
            this.renderResult(result);
            window.showToast('追溯分析完成', 'success');
        } catch (e) {
            window.showToast('分析失败: ' + e.message, 'error');
        } finally {
            btn.disabled = false;
            btn.textContent = '执行追溯分析';
        }
    }

    async generateDemoData() {
        try {
            const result = await ApiClient.generateDemoMaterialBindings();
            window.showToast(`已生成 ${result.generated_bindings} 条绑定数据`, 'success');
        } catch (e) {
            window.showToast('生成失败: ' + e.message, 'error');
        }
    }

    renderResult(result) {
        document.getElementById('material-summary-section').style.display = 'block';

        const summary = result.analysis_summary || {};
        document.getElementById('mat-analysis-summary').innerHTML = `
            <div class="rc-field"><span class="rc-label">分析晶圆数</span><span class="rc-value">${summary.total_wafers_analyzed || 0}</span></div>
            <div class="rc-field"><span class="rc-label">风险晶圆</span><span class="rc-value rc-highlight">${summary.risk_wafers || 0}</span></div>
            <div class="rc-field"><span class="rc-label">正常晶圆</span><span class="rc-value">${summary.normal_wafers || 0}</span></div>
            <div class="rc-field"><span class="rc-label">检验材料批次</span><span class="rc-value">${summary.material_batches_tested || 0}</span></div>
            <div class="rc-field"><span class="rc-label">可疑批次</span><span class="rc-value rc-highlight">${summary.suspicious_batches_found || 0}</span></div>
            <div class="rc-field"><span class="rc-label">检验方法</span><span class="rc-value">${summary.test_method || '--'}</span></div>
        `;

        const tbody = document.getElementById('material-table-body');
        const suspicious = result.suspicious_materials || [];
        if (suspicious.length === 0) {
            tbody.innerHTML = '<tr><td colspan="7" style="text-align:center;color:#5c6bc0;">未发现可疑原材料批次</td></tr>';
        } else {
            tbody.innerHTML = suspicious.map(s => `
                <tr>
                    <td>${s.material_type}</td>
                    <td>${s.material_batch_id}</td>
                    <td>${s.test_method}</td>
                    <td>${s.statistic.toFixed(4)}</td>
                    <td>${s.p_value < 0.001 ? '<0.001' : s.p_value.toFixed(4)}</td>
                    <td><span class="significant-badge ${s.is_significant ? 'yes' : 'no'}">${s.is_significant ? '显著' : '不显著'}</span></td>
                    <td>${s.affected_wafer_count}/${s.total_wafers_with_material}</td>
                    ${s.inferred_supplier ? '<td class="inferred-supplier">' + s.inferred_supplier + '</td>' : '<td>--</td>'}
                </tr>
            `).join('');
        }
    }

    async loadTraceChain() {
        const waferId = document.getElementById('mat-trace-wafer-input');
        if (!waferId || !waferId.value.trim()) { window.showToast('请输入晶圆ID', 'warning'); return; }
        try {
            const result = await ApiClient.getTraceChain(waferId.value.trim());
            const div = document.getElementById('mat-trace-chain');
            if (div) {
                div.style.display = 'block';
                div.innerHTML = `
                    <div class="stat-row"><span class="label">直接绑定</span><span class="value">${result.direct_bindings.length}</span></div>
                    <div class="stat-row"><span class="label">推断绑定</span><span class="value">${result.inferred_bindings.length}</span></div>
                    <div class="stat-row"><span class="label">概率关联</span><span class="value">${result.probabilistic_associations.length}</span></div>
                    <div class="stat-row"><span class="label">链完整度</span><span class="value">${(result.chain_completeness * 100).toFixed(1)}%</span></div>
                    <div class="stat-row"><span class="label">缺失数据</span><span class="value ${result.has_missing_data ? 'rc-highlight' : ''}">${result.has_missing_data ? '有' : '无'}</span></div>
                `;
            }
        } catch (e) {
            window.showToast('追溯链查询失败: ' + e.message, 'error');
        }
    }
}

window.MaterialTraceComponent = MaterialTraceComponent;
