// Component classes are loaded from independent modules via index.html script tags
// This file is kept for backward compatibility
if (typeof CNNClassifierComponent === 'undefined') {
    console.warn('CNNClassifierComponent not loaded - include cnn_classifier_component.js');
}
if (typeof VirtualMetrologyComponent === 'undefined') {
    console.warn('VirtualMetrologyComponent not loaded - include virtual_metrology_component.js');
}
if (typeof HotspotComponent === 'undefined') {
    console.warn('HotspotComponent not loaded - include hotspot_component.js');
}
if (typeof MaterialTraceComponent === 'undefined') {
    console.warn('MaterialTraceComponent not loaded - include material_trace_component.js');
}
