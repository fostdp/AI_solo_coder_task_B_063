(function () {
    let waferMap = null;
    let processAnalysis = null;
    let cnnClassifier = null;
    let virtualMetrology = null;
    let hotspotComp = null;
    let materialTrace = null;

    function init() {
        waferMap = new WaferMapComponent('wafer-canvas');
        processAnalysis = new ProcessAnalysisComponent();
        cnnClassifier = new CNNClassifierComponent();
        virtualMetrology = new VirtualMetrologyComponent();
        hotspotComp = new HotspotComponent();
        materialTrace = new MaterialTraceComponent();

        waferMap.onDefectClick = (defect) => waferMap.onDefectClick(defect);

        window.processAnalysis = processAnalysis;
        window.cnnClassifier = cnnClassifier;
        window.virtualMetrology = virtualMetrology;
        window.hotspotComp = hotspotComp;
        window.materialTrace = materialTrace;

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

                if (tabId === 'trend') processAnalysis.loadDefectTrend();
                if (tabId === 'ranking') processAnalysis.loadRankingData();
                if (tabId === 'alerts') processAnalysis.loadAlerts();
                if (tabId === 'classifier') cnnClassifier.loadWafers();
                if (tabId === 'vm') virtualMetrology.loadWafers();
                if (tabId === 'hotspot') hotspotComp.loadWafers();
            });
        });
    }

    function setupEventListeners() {
        document.getElementById('wafer-select').addEventListener('change', () => waferMap.onWaferSelect());
        document.getElementById('step-filter').addEventListener('change', () => {
            const waferId = document.getElementById('wafer-select').value;
            if (waferId) waferMap.loadDefects(waferId);
        });
        document.getElementById('defect-type-filter').addEventListener('change', () => {
            const waferId = document.getElementById('wafer-select').value;
            if (waferId) waferMap.loadDefects(waferId);
        });
        document.getElementById('heatmap-toggle').addEventListener('change', () => {
            const show = document.getElementById('heatmap-toggle').checked;
            waferMap.setShowHeatmap(show);
        });
        document.getElementById('btn-predict-yield').addEventListener('click', async () => {
            await waferMap.predictYield();
            await processAnalysis.loadDashboardSummary();
        });
        document.getElementById('close-detail-panel').addEventListener('click', () => {
            document.getElementById('defect-detail-panel').style.display = 'none';
            waferMap.selectedDefect = null;
            waferMap.draw();
        });
        document.getElementById('btn-analyze-root-cause').addEventListener('click', () => {
            processAnalysis.analyzeRootCause();
        });

        document.getElementById('hotspot-toggle').addEventListener('change', () => {
            const show = document.getElementById('hotspot-toggle').checked;
            waferMap.setShowHotspot(show);
        });

        document.getElementById('clf-wafer-select').addEventListener('change', () => cnnClassifier.onWaferSelect());
        document.getElementById('btn-classify').addEventListener('click', () => cnnClassifier.classify());
        document.getElementById('btn-classify-subtype').addEventListener('click', () => cnnClassifier.classifySubtype());

        document.getElementById('vm-wafer-select').addEventListener('change', () => virtualMetrology.onWaferSelect());
        document.getElementById('btn-vm-predict').addEventListener('click', () => virtualMetrology.predict());
        document.getElementById('btn-spc-film').addEventListener('click', () => virtualMetrology.loadSPCChart('film_thickness'));
        document.getElementById('btn-spc-cd').addEventListener('click', () => virtualMetrology.loadSPCChart('critical_dimension'));

        document.getElementById('btn-detect-hotspot').addEventListener('click', () => hotspotComp.detect());

        document.getElementById('mat-scope-select').addEventListener('change', () => {
            const scope = document.getElementById('mat-scope-select').value;
            document.getElementById('mat-batch-group').style.display = scope === 'batch' ? 'block' : 'none';
        });
        document.getElementById('btn-analyze-material').addEventListener('click', () => materialTrace.analyze());
        document.getElementById('btn-generate-demo-material').addEventListener('click', () => materialTrace.generateDemoData());
    }

    async function loadInitialData() {
        try {
            await processAnalysis.loadDashboardSummary();
            await waferMap.loadWaferList();
        } catch (e) {
            console.error('Failed to load initial data:', e);
            showToast('连接后端失败，请确保服务已启动', 'error');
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
