import joblib
import pandas as pd

artifact = joblib.load("crashworthiness_champion_v2.joblib")
models = artifact["models"]
features = artifact["features"]

def predict_specimen(specs: dict) -> dict:
    row = {col: specs.get(col, None) for col in features}
    X_new = pd.DataFrame([row])
    preds = {target: float(models[target].predict(X_new)[0]) for target in models}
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