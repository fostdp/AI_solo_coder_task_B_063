class HotspotComponent {
    constructor() {
        this.wafers = [];
    }

    async loadWafers() {
        try {
            this.wafers = await ApiClient.getWafers();
            const select = document.getElementById('hs-wafer-select');
            select.innerHTML = '<option value="">请选择晶圆...</option>';
            for (const w of this.wafers) {
                const opt = document.createElement('option');
                opt.value = w.wafer_id;
                const tag = w.status === 'risk' ? ' [风险]' : '';
                opt.textContent = `${w.wafer_id}${tag}`;
                select.appendChild(opt);
            }
            document.getElementById('btn-detect-hotspot').disabled = false;
        } catch (e) {
            window.showToast('加载晶圆列表失败', 'error');
        }
    }

    async detect() {
        const waferId = document.getElementById('hs-wafer-select').value;
        if (!waferId) { window.showToast('请选择晶圆', 'warning'); return; }

        const btn = document.getElementById('btn-detect-hotspot');
        btn.disabled = true;
        btn.textContent = '检测中...';

        try {
            const result = await ApiClient.detectHotspots(waferId);
            this.renderResult(result);
            window.showToast(`检测完成: ${result.total_hotspots} 个热点`, 'success');
        } catch (e) {
            window.showToast('检测失败: ' + e.message, 'error');
        } finally {
            btn.disabled = false;
            btn.textContent = '检测热点';
        }
    }

    renderResult(result) {
        document.getElementById('hotspot-summary-section').style.display = 'block';
        document.getElementById('hs-total').textContent = result.total_hotspots;
        document.getElementById('hs-high-risk').textContent = result.high_risk_count;
        document.getElementById('hs-model').textContent = result.model_used || '--';

        const tbody = document.getElementById('hotspot-table-body');
        tbody.innerHTML = result.hotspot_regions.map(r => `
            <tr>
                <td>${r.region_id}</td>
                <td>(${r.x.toFixed(1)}, ${r.y.toFixed(1)})</td>
                <td>${r.radius.toFixed(1)}</td>
                <td>${r.risk_score.toFixed(3)}</td>
                <td><span class="risk-badge ${r.risk_level}">${r.risk_level === 'high' ? '高' : r.risk_level === 'medium' ? '中' : '低'}</span></td>
                <td>${r.pattern_type || '--'}</td>
                <td>${r.layout_classification ? '<span class="layout-badge ' + r.layout_classification + '">' + r.layout_classification + '</span>' : '--'}</td>
                <td style="font-size:11px;max-width:200px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="${r.description || ''}">${r.description || '--'}</td>
            </tr>
        `).join('');
    }

    async loadLayoutStats() {
        try {
            const stats = await ApiClient.getLayoutStats();
            const div = document.getElementById('hs-layout-stats');
            if (div) {
                div.innerHTML = `
                    <div class="stat-row"><span class="label">版图分析</span><span class="value">${stats.layout_enabled ? '启用' : '禁用'}</span></div>
                    <div class="stat-row"><span class="label">误报减少</span><span class="value">${stats.false_positive_reduction_count}</span></div>
                `;
            }
        } catch (e) { }
    }
}

window.HotspotComponent = HotspotComponent;
