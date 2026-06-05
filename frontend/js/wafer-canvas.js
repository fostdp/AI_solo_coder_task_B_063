class WaferCanvas {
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

    _renderHeatmapGL() {
        if (!this.heatmapData || !this.gl) return;

        const gl = this.gl;
        const grid = this.heatmapData.heatmap;
        const gridSize = this.heatmapData.grid_size;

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

window.WaferCanvas = WaferCanvas;
