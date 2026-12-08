import os
import joblib
import numpy as np
import pandas as pd

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "crashworthiness_champion_v2.joblib")
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = "crashworthiness_champion_v2.joblib"

_artifact = joblib.load(MODEL_PATH)
_models = _artifact["models"]
_features = _artifact["features"]
_targets = _artifact["targets"]

def predict_specimen(specs: dict) -> dict:
    row = {col: specs.get(col, np.nan) for col in _features}
    X_new = pd.DataFrame([row])
    preds = {t: float(_models[t].predict(X_new)[0]) for t in _targets}
    preds["cfe_pct"] = max(0.0, min(100.0, preds["cfe_pct"]))
    return preds

if __name__ == "__main__":
    base_design = {
        "specimen_geometry": "Circular",
        "l_od_mm": 40.0,
        "w_id_mm": 20.0,
        "h_mm": 60.0,
        "t_mm": 1.2,
        "mass_g": 31.0,
        "material": "PLA",
        "density_g_cm3": 1.24,
        "process": "FDM",
        "layer_height_mm": 0.2,
        "wall_thickness_mm": 1.2,
        "nozzle_diameter_mm": 0.4,
        "nozzle_temp_c": 220,
        "bed_temp_c": 55,
        "extrusion_width_mm": 0.4,
        "orientation_deg": 0.0,
        "printing_speed_mm_s": 50.0,
        "displacement_mm": 42.0,
    }

    patterns = ["Honeycomb", "Gyroid", "Grid", "Archimedean Spiral", "Triangle", "Zigzag"]
    densities = [20.0, 30.0, 40.0]

    rows = []
    for pat in patterns:
        for dens in densities:
            candidate = {**base_design, "infill_pattern": pat, "infill_density_pct": dens}
            pred = predict_specimen(candidate)
            rows.append({"Pattern": pat, "Density_%": dens, **{k: round(v, 2) for k, v in pred.items()}})

    results_df = pd.DataFrame(rows).sort_values(by="sea_j_g", ascending=False)
    print("\n=== Virtual Screening: Top Designs Ranked by SEA (J/g) ===")
    print(results_df.to_string(index=False))