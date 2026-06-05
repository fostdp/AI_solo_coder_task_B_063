class ChartManager {
    constructor() {
        this.charts = {};
        this.chartDefaults = {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    labels: { color: '#9fa8da', font: { size: 11 } },
                },
            },
            scales: {
                x: {
                    ticks: { color: '#5c6bc0', font: { size: 10 } },
                    grid: { color: 'rgba(42, 48, 112, 0.5)' },
                },
                y: {
                    ticks: { color: '#5c6bc0', font: { size: 10 } },
                    grid: { color: 'rgba(42, 48, 112, 0.5)' },
                },
            },
        };
    }

    async renderDefectTrend(days = 30) {
        const data = await ApiClient.getDefectTrend(days);
        const ctx = document.getElementById('defect-trend-chart');
        if (!ctx) return;

        if (this.charts.defectTrend) this.charts.defectTrend.destroy();

        this.charts.defectTrend = new Chart(ctx, {
            type: 'line',
            data: {
                labels: data.map(d => d.date),
                datasets: [
                    {
                        label: '总缺陷数',
                        data: data.map(d => d.total_defects),
                        borderColor: '#ef5350',
                        backgroundColor: 'rgba(239, 83, 80, 0.1)',
                        fill: true,
                        tension: 0.3,
                    },
                    {
                        label: '颗粒',
                        data: data.map(d => d.particle_count),
                        borderColor: '#ef5350',
                        borderDash: [4, 2],
                        tension: 0.3,
                    },
                    {
                        label: '划痕',
                        data: data.map(d => d.scratch_count),
                        borderColor: '#42a5f5',
                        borderDash: [4, 2],
                        tension: 0.3,
                    },
                    {
                        label: '图案缺陷',
                        data: data.map(d => d.pattern_count),
                        borderColor: '#ffca28',
                        borderDash: [4, 2],
                        tension: 0.3,
                    },
                ],
            },
            options: {
                ...this.chartDefaults,
                plugins: {
                    ...this.chartDefaults.plugins,
                    tooltip: { mode: 'index', intersect: false },
                },
                interaction: { mode: 'nearest', axis: 'x', intersect: false },
            },
        });

        this._renderDefectTypePie(data);
    }

    _renderDefectTypePie(trendData) {
        const ctx = document.getElementById('defect-type-pie-chart');
        if (!ctx) return;

        const totalParticle = trendData.reduce((s, d) => s + d.particle_count, 0);
        const totalScratch = trendData.reduce((s, d) => s + d.scratch_count, 0);
        const totalPattern = trendData.reduce((s, d) => s + d.pattern_count, 0);

        if (this.charts.defectTypePie) this.charts.defectTypePie.destroy();

        this.charts.defectTypePie = new Chart(ctx, {
            type: 'doughnut',
            data: {
                labels: ['颗粒', '划痕', '图案缺陷'],
                datasets: [{
                    data: [totalParticle, totalScratch, totalPattern],
                    backgroundColor: [
                        'rgba(239, 83, 80, 0.8)',
                        'rgba(66, 165, 245, 0.8)',
                        'rgba(255, 202, 40, 0.8)',
                    ],
                    borderColor: [
                        '#ef5350',
                        '#42a5f5',
                        '#ffca28',
                    ],
                    borderWidth: 2,
                }],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        position: 'bottom',
                        labels: { color: '#9fa8da', font: { size: 11 } },
                    },
                },
            },
        });
    }

    async renderStepYieldRanking() {
        const data = await ApiClient.getStepYieldRanking(20);
        const ctx = document.getElementById('step-yield-ranking-chart');
        if (!ctx) return;

        if (this.charts.stepYield) this.charts.stepYield.destroy();

        const sorted = [...data].sort((a, b) => a.yield_rate - b.yield_rate);

        this.charts.stepYield = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: sorted.map(d => d.step_name || d.step_id),
                datasets: [{
                    label: '良率 (%)',
                    data: sorted.map(d => d.yield_rate),
                    backgroundColor: sorted.map(d =>
                        d.yield_rate >= 95 ? 'rgba(102, 187, 106, 0.7)' :
                        d.yield_rate >= 90 ? 'rgba(255, 167, 38, 0.7)' :
                        'rgba(239, 83, 80, 0.7)'
                    ),
                    borderColor: sorted.map(d =>
                        d.yield_rate >= 95 ? '#66bb6a' :
                        d.yield_rate >= 90 ? '#ffa726' :
                        '#ef5350'
                    ),
                    borderWidth: 1,
                }],
            },
            options: {
                ...this.chartDefaults,
                indexAxis: 'y',
                plugins: {
                    ...this.chartDefaults.plugins,
                    legend: { display: false },
                },
                scales: {
                    x: {
                        ...this.chartDefaults.scales.x,
                        min: 0,
                        max: 100,
                    },
                    y: {
                        ...this.chartDefaults.scales.y,
                        ticks: { color: '#9fa8da', font: { size: 10 } },
                    },
                },
            },
        });
    }

    async renderEquipmentAnomaly() {
        const data = await ApiClient.getEquipmentAnomalyRanking(20);
        const ctx = document.getElementById('equipment-anomaly-chart');
        if (!ctx) return;

        if (this.charts.equipmentAnomaly) this.charts.equipmentAnomaly.destroy();

        this.charts.equipmentAnomaly = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: data.map(d => d.equipment_name || d.equipment_id),
                datasets: [
                    {
                        label: '异常分数',
                        data: data.map(d => d.anomaly_score),
                        backgroundColor: 'rgba(171, 71, 188, 0.7)',
                        borderColor: '#ab47bc',
                        borderWidth: 1,
                        yAxisID: 'y',
                    },
                    {
                        label: '告警次数',
                        data: data.map(d => d.alert_count),
                        type: 'line',
                        borderColor: '#ffa726',
                        backgroundColor: 'rgba(255, 167, 38, 0.2)',
                        borderWidth: 2,
                        pointRadius: 4,
                        yAxisID: 'y1',
                    },
                ],
            },
            options: {
                ...this.chartDefaults,
                scales: {
                    x: {
                        ...this.chartDefaults.scales.x,
                        ticks: { color: '#9fa8da', font: { size: 9 }, maxRotation: 45 },
                    },
                    y: {
                        ...this.chartDefaults.scales.y,
                        position: 'left',
                        title: { display: true, text: '异常分数', color: '#9fa8da' },
                    },
                    y1: {
                        ...this.chartDefaults.scales.y,
                        position: 'right',
                        title: { display: true, text: '告警次数', color: '#9fa8da' },
                        grid: { drawOnChartArea: false },
                    },
                },
            },
        });
    }

    destroyAll() {
        Object.values(this.charts).forEach(c => c.destroy());
        this.charts = {};
    }
}

window.ChartManager = ChartManager;
