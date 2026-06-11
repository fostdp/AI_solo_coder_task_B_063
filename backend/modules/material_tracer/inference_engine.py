_inferred_count = 0


def infer_missing_supplier(batch_id: str, material_type: str, known_material_types: list) -> dict:
    global _inferred_count

    supplier_prefix_map = {
        "SIL": "Silicon_Corp",
        "PHO": "PhotoChem_Ltd",
        "CHE": "ChemSupply_Inc",
        "GAS": "GasTech_Co",
        "SLU": "SlurryPro_Ltd",
    }

    if batch_id and batch_id.startswith("BLN-"):
        parts = batch_id.split("-")
        if len(parts) >= 3:
            prefix = parts[1]
            if prefix in supplier_prefix_map:
                _inferred_count += 1
                return {
                    "inferred_supplier": supplier_prefix_map[prefix],
                    "inference_method": "batch_id_pattern",
                    "confidence": 0.8,
                }
            else:
                _inferred_count += 1
                return {
                    "inferred_supplier": f"Inferred_Supplier_{prefix}",
                    "inference_method": "batch_id_pattern",
                    "confidence": 0.8,
                }

    material_type_defaults = {
        "silicon_wafer": "Silicon_Corp",
        "photoresist": "PhotoChem_Ltd",
        "chemicals": "ChemSupply_Inc",
        "gas": "GasTech_Co",
        "slurry": "SlurryPro_Ltd",
    }

    default_supplier = material_type_defaults.get(material_type, f"Inferred_Supplier_{material_type}")
    _inferred_count += 1
    return {
        "inferred_supplier": default_supplier,
        "inference_method": "material_type_default",
        "confidence": 0.5,
    }


def compute_association_probability(wafer_id: str, material_batch_id: str,
                                     material_type: str, known_material_types: list,
                                     confidence_threshold: float) -> dict:
    factors = {}
    probability = 0.1

    if material_batch_id and "-" in material_batch_id:
        batch_prefix = material_batch_id.split("-")[0] if "-" in material_batch_id else ""
        wafer_prefix = wafer_id.split("-")[0] if "-" in wafer_id else ""
        if batch_prefix and wafer_prefix and batch_prefix == wafer_prefix:
            probability += 0.3
            factors["time_proximity"] = 0.3
        else:
            factors["time_proximity"] = 0.0
    else:
        factors["time_proximity"] = 0.0

    if material_type in known_material_types:
        probability += 0.2
        factors["material_type_consistency"] = 0.2
    else:
        factors["material_type_consistency"] = 0.0

    factors["existing_similar_bindings"] = 0.2
    probability += 0.2

    factors["random_base"] = 0.1

    probability = min(probability, 1.0)

    link_type = "probable_link" if probability >= confidence_threshold else "unlikely_link"

    return {
        "wafer_id": wafer_id,
        "material_batch_id": material_batch_id,
        "material_type": material_type,
        "association_probability": round(probability, 4),
        "factors": factors,
        "link_type": link_type,
    }


def get_inference_stats() -> dict:
    return {"inferred_count": _inferred_count}
