class CNNClassifierComponent {
    constructor() {
        this.wafers = [];
        this.defects = [];
    }

    async loadWafers() {
        try {
            this.wafers = await ApiClient.getWafers();
            const select = document.getElementById('clf-wafer-select');
            select.innerHTML = '<option value="">请选择晶圆...</option>';
            for (const w of this.wafers) {
                const opt = document.createElement('option');
                opt.value = w.wafer_id;
                opt.textContent = w.wafer_id;
                select.appendChild(opt);
            }
        } catch (e) {
            window.showToast('加载晶圆列表失败', 'error');
        }
    }

    async onWaferSelect() {
        const waferId = document.getElementById('clf-wafer-select').value;
        if (!waferId) {
            document.getElementById('btn-classify').disabled = true;
            document.getElementById('btn-classify-subtype').disabled = true;
            return;
        }
        try {
            this.defects = await ApiClient.getDefects(waferId);
            const select = document.getElementById('clf-defect-select');
            select.innerHTML = '<option value="">请选择缺陷...</option>';
            for (const d of this.defects) {
                const opt = document.createElement('option');
                opt.value = d.defect_id;
                opt.textContent = `${d.defect_id} (${d.defect_type}, ${d.x.toFixed(1)},${d.y.toFixed(1)})`;
                select.appendChild(opt);
            }
            document.getElementById('btn-classify').disabled = false;
        } catch (e) {
            window.showToast('加载缺陷失败', 'error');
        }
    }

    async classify() {
        const defectId = document.getElementById('clf-defect-select').value;
        if (!defectId) { window.showToast('请选择缺陷', 'warning'); return; }

        const btn = document.getElementById('btn-classify');
        btn.disabled = true;
        btn.textContent = '分类中...';

        try {
            const result = await ApiClient.classifyDefect(defectId);
            this.renderResult(result);
            document.getElementById('btn-classify-subtype').disabled = false;
            window.showToast('CNN分类完成', 'success');
        } catch (e) {
            window.showToast('分类失败: ' + e.message, 'error');
        } finally {
            btn.disabled = false;
            btn.textContent = 'CNN分类';
        }
    }

    async classifySubtype() {
        const defectId = document.getElementById('clf-defect-select').value;
        if (!defectId) return;

        try {
            const result = await ApiClient.classifyDefectSubtype(defectId);
            document.getElementById('clf-subtype-card').style.display = 'block';
            document.getElementById('clf-sub-main-type').textContent = result.main_type;
            document.getElementById('clf-sub-type').textContent = result.sub_type || '--';
            document.getElementById('clf-sub-confidence').textContent = result.sub_confidence ? (result.sub_confidence * 100).toFixed(1) + '%' : '--';
        } catch (e) {
            window.showToast('细分类失败', 'error');
        }
    }

    renderResult(result) {
        document.getElementById('classifier-results').style.display = 'grid';

        const typeNames = { particle: '颗粒', scratch: '划痕', pattern: '图案缺陷' };
        document.getElementById('clf-predicted-type').textContent = typeNames[result.predicted_type] || result.predicted_type;
        document.getElementById('clf-confidence').textContent = (result.confidence * 100).toFixed(1) + '%';
        document.getElementById('clf-model-name').textContent = result.model_name || '--';
        document.getElementById('clf-inference-time').textContent = result.inference_time_ms ? result.inference_time_ms.toFixed(1) + 'ms' : '--';

        if (result.is_novel) {
            document.getElementById('clf-novel-badge').style.display = 'inline-block';
        } else {
            document.getElementById('clf-novel-badge').style.display = 'none';
        }

        const barsDiv = document.getElementById('clf-probability-bars');
        if (result.all_probabilities) {
            barsDiv.innerHTML = Object.entries(result.all_probabilities).map(([type, prob]) => {
                const name = typeNames[type] || type;
                const pct = (prob * 100).toFixed(1);
                return `
                    <div class="prob-bar-container">
                        <div class="prob-bar-label"><span>${name}</span><span>${pct}%</span></div>
                        <div class="prob-bar"><div class="prob-bar-fill ${type}" style="width:${pct}%"></div></div>
                    </div>
                `;
            }).join('');
        }

        const statsDiv = document.getElementById('clf-stats');
        statsDiv.innerHTML = `
            <div class="stat-row"><span class="label">预测类型</span><span class="value">${typeNames[result.predicted_type] || result.predicted_type}</span></div>
            <div class="stat-row"><span class="label">置信度</span><span class="value">${(result.confidence * 100).toFixed(1)}%</span></div>
            <div class="stat-row"><span class="label">模型</span><span class="value">${result.model_name || '--'}</span></div>
            <div class="stat-row"><span class="label">新颖缺陷</span><span class="value">${result.is_novel ? '是' : '否'}</span></div>
        `;
    }

    async submitFeedback() {
        const defectId = document.getElementById('clf-defect-select').value;
        const correctType = document.getElementById('clf-feedback-type').value;
        if (!defectId || !correctType) { window.showToast('请选择缺陷和正确类型', 'warning'); return; }
        try {
            await ApiClient.submitClassificationFeedback(defectId, correctType);
            window.showToast('反馈已提交，增量学习将自动触发', 'success');
        } catch (e) {
            window.showToast('反馈提交失败: ' + e.message, 'error');
        }
    }

    async loadFeedbackStats() {
        try {
            const stats = await ApiClient.getFeedbackStats();
            const div = document.getElementById('clf-feedback-stats');
            if (div) {
                div.innerHTML = `
                    <div class="stat-row"><span class="label">反馈数</span><span class="value">${stats.feedback_count}</span></div>
                    <div class="stat-row"><span class="label">缓冲区</span><span class="value">${stats.buffer_size}</span></div>
                    <div class="stat-row"><span class="label">类别数</span><span class="value">${stats.num_classes}</span></div>
                    <div class="stat-row"><span class="label">类别</span><span class="value">${stats.class_labels.join(', ')}</span></div>
                `;
            }
        } catch (e) { }
    }
}

window.CNNClassifierComponent = CNNClassifierComponent;
