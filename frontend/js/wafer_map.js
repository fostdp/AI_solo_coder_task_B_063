class WaferMapComponent {
    constructor(canvasId) {
        this.canvas = document.getElementById(canvasId);
        this.ctx = this.canvas.getContext('2d');
        this.defects = [];
        this.heatmapData = null;
        this.showHeatmap = false;
        this.waferRadius = 150;
        this.centerX = this.canvas.width / 2;
        this.centerY = this.canvas.height / 2;
        this.scale = (this.canvas.width / 2 - 40) / this.waferRadius;
        this.hoveredDefect = null;
        this.selectedDefect = null;
        this.onDefectClick = null;
        this.allWafers = [];
        this.currentDefects = [];

        this._semCache = new Map();
        this._detailCache = new Map();
        this._prevHeatmapBuffers = { pos: null, int: null };

        this.hotspotRegions = [];
        this.showHotspot = false;

        this._initWebGL();
        this._bindEvents();
        this.draw();
    }

    _initWebGL() {
        this.glCanvas = document.createElement('canvas');
        this.glCanvas.width = this.canvas.width;
        this.glCanvas.height = this.canvas.height;
        this.gl = this.glCanvas.getContext('webgl', { alpha: true, premultipliedAlpha: false });

        if (!this.gl) {
            console.warn('WebGL not available, using Canvas 2D fallback for heatmap');
            return;
        }

        this._initShaders();
    }

    _initShaders() {
        const gl = this.gl;

        const vertSrc = `
            attribute vec2 a_position;
            attribute float a_intensity;
            varying float v_intensity;
            void main() {
                gl_Position = vec4(a_position, 0.0, 1.0);
                v_intensity = a_intensity;
            }
        `;

        const fragSrc = `
            precision mediump float;
            varying float v_intensity;
            void main() {
                float r = 0.0;
                float g = 0.0;
                float b = 0.0;
                if (v_intensity < 0.25) {
                    r = 0.0;
                    g = v_intensity * 4.0;
                    b = 1.0;
                } else if (v_intensity < 0.5) {
                    r = 0.0;
                    g = 1.0;
                    b = 1.0 - (v_intensity - 0.25) * 4.0;
                } else if (v_intensity < 0.75) {
                    r = (v_intensity - 0.5) * 4.0;
                    g = 1.0;
                    b = 0.0;
                } else {
                    r = 1.0;
                    g = 1.0 - (v_intensity - 0.75) * 4.0;
                    b = 0.0;
                }
                gl_FragColor = vec4(r, g, b, v_intensity * 0.6);
            }
        `;

        const vertShader = gl.createShader(gl.VERTEX_SHADER);
        gl.shaderSource(vertShader, vertSrc);
        gl.compileShader(vertShader);

        const fragShader = gl.createShader(gl.FRAGMENT_SHADER);
        gl.shaderSource(fragShader, fragSrc);
        gl.compileShader(fragShader);

        this.program = gl.createProgram();
        gl.attachShader(this.program, vertShader);
        gl.attachShader(this.program, fragShader);
        gl.linkProgram(this.program);

        this.posLoc = gl.getAttribLocation(this.program, 'a_position');
        this.intensityLoc = gl.getAttribLocation(this.program, 'a_intensity');
    }

    setDefects(defects) {
        this.defects = defects || [];
        this.draw();
    }

    setHeatmap(heatmapData) {
        this.heatmapData = heatmapData;
        this._renderHeatmapGL();
        this.draw();
    }

    setShowHeatmap(show) {
        this.showHeatmap = show;
        this.draw();
    }

    setHotspotRegions(regions) {
        this.hotspotRegions = regions || [];
        this.draw();
    }

    setShowHotspot(show) {
        this.showHotspot = show;
        const legend = document.getElementById('hotspot-legend');
        if (legend) legend.style.display = show ? 'block' : 'none';
        this.draw();
    }

    _renderHeatmapGL() {
        if (!this.heatmapData || !this.gl) return;

        const gl = this.gl;
        const grid = this.heatmapData.heatmap;
        const gridSize = this.heatmapData.grid_size;

        if (this._prevHeatmapBuffers.pos) {
            gl.deleteBuffer(this._prevHeatmapBuffers.pos);
        }
        if (this._prevHeatmapBuffers.int) {
            gl.deleteBuffer(this._prevHeatmapBuffers.int);
        }

        gl.viewport(0, 0, this.glCanvas.width, this.glCanvas.height);
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.useProgram(this.program);

        const positions = [];
        const intensities = [];
        const cellW = (2 * this.waferRadius) / gridSize;
        const halfW = this.canvas.width / 2;

        for (let row = 0; row < gridSize; row++) {
            for (let col = 0; col < gridSize; col++) {
                const intensity = grid[row][col];
                if (intensity < 0.01) continue;

                const wx = -this.waferRadius + col * cellW;
                const wy = -this.waferRadius + row * cellW;
                const cx = wx + cellW / 2;
                const cy = wy + cellW / 2;

                if (Math.sqrt(cx * cx + cy * cy) > this.waferRadius) continue;

                const x1 = ((this.centerX + wx * this.scale) / halfW) - 1;
                const y1 = 1 - ((this.centerY + wy * this.scale) / halfW);
                const x2 = ((this.centerX + (wx + cellW) * this.scale) / halfW) - 1;
                const y2 = 1 - ((this.centerY + (wy + cellW) * this.scale) / halfW);

                positions.push(x1, y1, x2, y1, x1, y2);
                positions.push(x1, y2, x2, y1, x2, y2);
                for (let i = 0; i < 6; i++) intensities.push(intensity);
            }
        }

        if (positions.length === 0) return;

        const posBuf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(positions), gl.STATIC_DRAW);
        gl.enableVertexAttribArray(this.posLoc);
        gl.vertexAttribPointer(this.posLoc, 2, gl.FLOAT, false, 0, 0);

        const intBuf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, intBuf);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(intensities), gl.STATIC_DRAW);
        gl.enableVertexAttribArray(this.intensityLoc);
        gl.vertexAttribPointer(this.intensityLoc, 1, gl.FLOAT, false, 0, 0);

        this._prevHeatmapBuffers = { pos: posBuf, int: intBuf };

        gl.drawArrays(gl.TRIANGLES, 0, positions.length / 2);
    }

    _bindEvents() {
        this.canvas.addEventListener('mousemove', (e) => this._onMouseMove(e));
        this.canvas.addEventListener('click', (e) => this._onClick(e));
    }

    _onMouseMove(e) {
        const rect = this.canvas.getBoundingClientRect();
        const mx = (e.clientX - rect.left) * (this.canvas.width / rect.width);
        const my = (e.clientY - rect.top) * (this.canvas.height / rect.height);

        this.hoveredDefect = null;
        for (const d of this.defects) {
            const sx = this.centerX + d.x * this.scale;
            const sy = this.centerY - d.y * this.scale;
            if (Math.hypot(mx - sx, my - sy) < 8) {
                this.hoveredDefect = d;
                this.canvas.style.cursor = 'pointer';
                break;
            }
        }
        if (!this.hoveredDefect) {
            this.canvas.style.cursor = 'default';
        }
        this.draw();
    }

    _onClick(e) {
        if (this.hoveredDefect) {
            this.selectedDefect = this.hoveredDefect;
            this.draw();
            if (this.onDefectClick) {
                this.onDefectClick(this.selectedDefect);
            }
        }
    }

    draw() {
        const ctx = this.ctx;
        const w = this.canvas.width;
        const h = this.canvas.height;
        ctx.clearRect(0, 0, w, h);

        this._drawWaferBackground(ctx);

        if (this.showHeatmap && this.glCanvas) {
            ctx.globalAlpha = 0.7;
            ctx.drawImage(this.glCanvas, 0, 0);
            ctx.globalAlpha = 1.0;
        }

        this._drawDefects(ctx);

        if (this.showHotspot && this.hotspotRegions.length > 0) {
            this._drawHotspotRegions(ctx);
        }

        if (this.hoveredDefect) {
            this._drawTooltip(ctx, this.hoveredDefect);
        }

        if (this.selectedDefect) {
            this._drawSelection(ctx, this.selectedDefect);
        }
    }

    _drawWaferBackground(ctx) {
        const cx = this.centerX;
        const cy = this.centerY;
        const r = this.waferRadius * this.scale;

        ctx.save();

        const grad = ctx.createRadialGradient(cx, cy, 0, cx, cy, r);
        grad.addColorStop(0, '#1a2744');
        grad.addColorStop(0.7, '#162040');
        grad.addColorStop(1, '#0e1530');
        ctx.beginPath();
        ctx.arc(cx, cy, r, 0, Math.PI * 2);
        ctx.fillStyle = grad;
        ctx.fill();

        ctx.beginPath();
        ctx.arc(cx, cy, r, 0, Math.PI * 2);
        ctx.strokeStyle = '#3a5f8a';
        ctx.lineWidth = 2;
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(cx, cy, r * 0.7, 0, Math.PI * 2);
        ctx.strokeStyle = 'rgba(58, 95, 138, 0.3)';
        ctx.lineWidth = 1;
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(cx, cy, r * 0.4, 0, Math.PI * 2);
        ctx.strokeStyle = 'rgba(58, 95, 138, 0.2)';
        ctx.stroke();

        ctx.strokeStyle = 'rgba(58, 95, 138, 0.15)';
        ctx.lineWidth = 0.5;
        for (let x = -r; x <= r; x += r / 6) {
            const halfH = Math.sqrt(Math.max(0, r * r - x * x));
            ctx.beginPath();
            ctx.moveTo(cx + x, cy - halfH);
            ctx.lineTo(cx + x, cy + halfH);
            ctx.stroke();
        }
        for (let y = -r; y <= r; y += r / 6) {
            const halfW = Math.sqrt(Math.max(0, r * r - y * y));
            ctx.beginPath();
            ctx.moveTo(cx - halfW, cy + y);
            ctx.lineTo(cx + halfW, cy + y);
            ctx.stroke();
        }

        ctx.beginPath();
        ctx.arc(cx, cy, 3, 0, Math.PI * 2);
        ctx.fillStyle = '#3a5f8a';
        ctx.fill();

        ctx.restore();
    }

    _drawDefects(ctx) {
        for (const d of this.defects) {
            const sx = this.centerX + d.x * this.scale;
            const sy = this.centerY - d.y * this.scale;

            const dist = Math.sqrt(d.x * d.x + d.y * d.y);
            if (dist > this.waferRadius) continue;

            ctx.save();
            const severity = d.severity || 1;
            const size = 3 + severity * 1.5;

            switch (d.defect_type) {
                case 'particle':
                    this._drawParticle(ctx, sx, sy, size);
                    break;
                case 'scratch':
                    this._drawScratch(ctx, sx, sy, size);
                    break;
                case 'pattern':
                    this._drawPattern(ctx, sx, sy, size);
                    break;
            }
            ctx.restore();
        }
    }

    _drawParticle(ctx, x, y, size) {
        ctx.beginPath();
        ctx.arc(x, y, size, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(239, 83, 80, 0.8)';
        ctx.fill();
        ctx.beginPath();
        ctx.arc(x, y, size + 2, 0, Math.PI * 2);
        ctx.strokeStyle = 'rgba(239, 83, 80, 0.3)';
        ctx.lineWidth = 1;
        ctx.stroke();
    }

    _drawScratch(ctx, x, y, size) {
        ctx.strokeStyle = '#42a5f5';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(x - size, y - size);
        ctx.lineTo(x + size, y + size);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(x + size, y - size);
        ctx.lineTo(x - size, y + size);
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(x, y, size + 2, 0, Math.PI * 2);
        ctx.strokeStyle = 'rgba(66, 165, 245, 0.3)';
        ctx.lineWidth = 1;
        ctx.stroke();
    }

    _drawPattern(ctx, x, y, size) {
        ctx.fillStyle = '#ffca28';
        ctx.beginPath();
        ctx.moveTo(x, y - size * 1.2);
        ctx.lineTo(x + size, y + size * 0.7);
        ctx.lineTo(x - size, y + size * 0.7);
        ctx.closePath();
        ctx.fill();

        ctx.beginPath();
        ctx.moveTo(x, y - size * 1.2 - 2);
        ctx.lineTo(x + size + 2, y + size * 0.7 + 2);
        ctx.lineTo(x - size - 2, y + size * 0.7 + 2);
        ctx.closePath();
        ctx.strokeStyle = 'rgba(255, 202, 40, 0.3)';
        ctx.lineWidth = 1;
        ctx.stroke();
    }

    _drawTooltip(ctx, defect) {
        const sx = this.centerX + defect.x * this.scale;
        const sy = this.centerY - defect.y * this.scale;
        const typeNames = { particle: '颗粒', scratch: '划痕', pattern: '图案缺陷' };
        const text = `${typeNames[defect.defect_type] || defect.defect_type} (${defect.x.toFixed(1)}, ${defect.y.toFixed(1)})`;

        ctx.save();
        ctx.font = '12px Microsoft YaHei, sans-serif';
        const metrics = ctx.measureText(text);
        const tw = metrics.width + 16;
        const th = 24;
        let tx = sx + 10;
        let ty = sy - 30;
        if (tx + tw > this.canvas.width) tx = sx - tw - 10;
        if (ty < 0) ty = sy + 15;

        ctx.fillStyle = 'rgba(26, 31, 78, 0.95)';
        ctx.strokeStyle = '#42a5f5';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.roundRect(tx, ty, tw, th, 4);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = '#e8eaf6';
        ctx.fillText(text, tx + 8, ty + 16);
        ctx.restore();
    }

    _drawSelection(ctx, defect) {
        const sx = this.centerX + defect.x * this.scale;
        const sy = this.centerY - defect.y * this.scale;

        ctx.save();
        ctx.strokeStyle = '#26c6da';
        ctx.lineWidth = 2;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.arc(sx, sy, 12, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.restore();
    }

    _drawHotspotRegions(ctx) {
        const riskColors = {
            high: { fill: 'rgba(239, 83, 80, 0.15)', stroke: 'rgba(239, 83, 80, 0.8)' },
            medium: { fill: 'rgba(255, 167, 38, 0.15)', stroke: 'rgba(255, 167, 38, 0.8)' },
            low: { fill: 'rgba(255, 202, 40, 0.1)', stroke: 'rgba(255, 202, 40, 0.6)' },
        };

        for (const region of this.hotspotRegions) {
            const sx = this.centerX + region.x * this.scale;
            const sy = this.centerY - region.y * this.scale;
            const sr = region.radius * this.scale;

            const colors = riskColors[region.risk_level] || riskColors.low;

            ctx.save();
            ctx.beginPath();
            ctx.arc(sx, sy, sr, 0, Math.PI * 2);
            ctx.fillStyle = colors.fill;
            ctx.fill();
            ctx.strokeStyle = colors.stroke;
            ctx.lineWidth = 2;
            ctx.setLineDash([6, 3]);
            ctx.stroke();
            ctx.setLineDash([]);

            ctx.font = '10px Microsoft YaHei, sans-serif';
            ctx.fillStyle = colors.stroke;
            ctx.textAlign = 'center';
            ctx.fillText(region.risk_level.toUpperCase(), sx, sy - sr - 4);
            ctx.fillText(region.risk_score.toFixed(2), sx, sy + 4);
            ctx.restore();
        }
    }

    async loadWaferList() {
        try {
            const resp = await fetch('/api/defects/wafer/list');
            if (resp.ok) {
                this.allWafers = await resp.json();
            } else {
                this.allWafers = [];
            }
        } catch (e) {
            this.allWafers = [];
        }

        const select = document.getElementById('wafer-select');
        select.innerHTML = '<option value="">请选择晶圆...</option>';

        for (const w of this.allWafers) {
            const opt = document.createElement('option');
            opt.value = w.wafer_id;
            const statusTag = w.status === 'risk' ? ' [风险]' : '';
            opt.textContent = `${w.wafer_id}${statusTag}`;
            select.appendChild(opt);
        }

        if (this.allWafers.length > 0) {
            select.value = this.allWafers[0].wafer_id;
            await this.onWaferSelect();
        }
    }

    async onWaferSelect() {
        const waferId = document.getElementById('wafer-select').value;
        if (!waferId) {
            document.getElementById('btn-predict-yield').disabled = true;
            return;
        }

        document.getElementById('btn-predict-yield').disabled = false;

        await this.loadDefects(waferId);
        await this.loadHeatmap(waferId);
        await this.loadStepFilter(waferId);
    }

    async loadDefects(waferId) {
        const stepId = document.getElementById('step-filter').value;
        const defectType = document.getElementById('defect-type-filter').value;

        try {
            this.currentDefects = await ApiClient.getDefects(waferId, stepId, defectType);
            this.setDefects(this.currentDefects);
            this.updateDefectStats(this.currentDefects);
        } catch (e) {
            console.error('Failed to load defects:', e);
            window.showToast('加载缺陷数据失败', 'error');
        }
    }

    async loadHeatmap(waferId) {
        try {
            const data = await ApiClient.getHeatmap(waferId, 30);
            this.setHeatmap(data);
        } catch (e) {
            console.error('Failed to load heatmap:', e);
        }
    }

    async loadStepFilter(waferId) {
        const steps = [...new Set(this.currentDefects.map(d => d.step_id))].sort();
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

    updateDefectStats(defects) {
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

    async onDefectClick(defect) {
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

        if (this._semCache.has(defect.defect_id)) {
            const cachedUrl = this._semCache.get(defect.defect_id);
            const img = document.getElementById('sem-image');
            img.src = cachedUrl;
            img.style.display = 'block';
        } else {
            try {
                const semData = await ApiClient.getSemImage(defect.defect_id);
                this._semCache.set(defect.defect_id, semData.sem_image_url);
                const img = document.getElementById('sem-image');
                img.src = semData.sem_image_url;
                img.style.display = 'block';
            } catch (e) {
                document.getElementById('sem-image').style.display = 'none';
            }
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

    async predictYield() {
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

            return result;
        } catch (e) {
            window.showToast('良率预测失败: ' + e.message, 'error');
        } finally {
            btn.disabled = false;
            btn.textContent = '预测良率';
        }
    }

    resize(width, height) {
        this.canvas.width = width;
        this.canvas.height = height;
        this.centerX = width / 2;
        this.centerY = height / 2;
        this.scale = (Math.min(width, height) / 2 - 40) / this.waferRadius;
        if (this.glCanvas) {
            this.glCanvas.width = width;
            this.glCanvas.height = height;
        }
        this.draw();
    }
}

window.WaferMapComponent = WaferMapComponent;
