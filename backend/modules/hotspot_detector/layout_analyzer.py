import math
import numpy as np

_false_positive_count = 0
min_pattern_density = 0.3
max_feature_spacing = 15.0


def extract_layout_features(hotspot, defects, min_pattern_density=0.3, max_feature_spacing=15.0, wafer_radius=150.0):
    hs_x = hotspot.get("x", 0)
    hs_y = hotspot.get("y", 0)
    hs_radius = hotspot.get("radius", 0)

    region_defects = []
    for d in defects:
        dx = d.get("x", 0) - hs_x
        dy = d.get("y", 0) - hs_y
        dist = np.sqrt(dx ** 2 + dy ** 2)
        if dist <= hs_radius:
            region_defects.append(d)

    count_in_region = len(region_defects)

    if hs_radius > 0:
        pattern_density = count_in_region / (math.pi * hs_radius ** 2)
    else:
        pattern_density = 0

    if count_in_region > 1:
        coords = np.array([[d.get("x", 0), d.get("y", 0)] for d in region_defects])
        pairwise_dists = []
        for i in range(len(coords)):
            for j in range(i + 1, len(coords)):
                pairwise_dists.append(np.sqrt(np.sum((coords[i] - coords[j]) ** 2)))
        feature_spacing = float(np.mean(pairwise_dists))
    else:
        feature_spacing = 0.0

    edge_threshold = wafer_radius - 0.2 * wafer_radius
    edge_count = sum(
        1 for d in region_defects
        if np.sqrt(d.get("x", 0) ** 2 + d.get("y", 0) ** 2) >= edge_threshold
    )
    edge_density_ratio = edge_count / count_in_region if count_in_region > 0 else 0.0

    severities = [d.get("severity", 1.0) for d in region_defects]
    if severities:
        severity_distribution = {
            "mean": float(np.mean(severities)),
            "std": float(np.std(severities)),
            "max": float(np.max(severities)),
        }
    else:
        severity_distribution = {"mean": 0.0, "std": 0.0, "max": 0.0}

    type_diversity = len(set(d.get("defect_type", "unknown") for d in region_defects))

    if count_in_region > 1 and hs_radius > 0:
        avg_pair_dist = feature_spacing
        cluster_compactness = (count_in_region * math.pi * (avg_pair_dist / 2) ** 2) / (math.pi * hs_radius ** 2)
    else:
        cluster_compactness = 0.0

    return {
        "pattern_density": pattern_density,
        "feature_spacing": feature_spacing,
        "edge_density_ratio": edge_density_ratio,
        "severity_distribution": severity_distribution,
        "type_diversity": type_diversity,
        "cluster_compactness": cluster_compactness,
    }


def classify_hotspot_with_layout(hotspot, layout_features, min_pattern_density=0.3, max_feature_spacing=15.0):
    global _false_positive_count
    updated = dict(hotspot)
    risk_score = hotspot.get("risk_score", 0)
    classification = "confirmed_hotspot"
    adjusted_risk_score = risk_score

    if layout_features["pattern_density"] < min_pattern_density and layout_features["type_diversity"] <= 1:
        classification = "likely_false_positive"
        adjusted_risk_score = risk_score * 0.3
        _false_positive_count += 1
    elif layout_features["feature_spacing"] > max_feature_spacing and layout_features["severity_distribution"]["std"] < 0.5:
        classification = "scattered_noise"
        adjusted_risk_score = risk_score * 0.2
        _false_positive_count += 1
    elif layout_features["edge_density_ratio"] > 0.8:
        classification = "edge_artifact"
        adjusted_risk_score = risk_score * 0.5

    updated["layout_classification"] = classification
    updated["layout_features"] = layout_features
    updated["adjusted_risk_score"] = round(adjusted_risk_score, 4)

    return updated


def get_stats():
    return {"false_positive_reduction_count": _false_positive_count, "min_pattern_density": min_pattern_density, "max_feature_spacing": max_feature_spacing}
