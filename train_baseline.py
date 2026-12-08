import hashlib
import re
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

# 1. Load cleaned CSV (or auto-clean if raw Excel/headers are detected)
DATA_PATH = "data/utm_crashworthiness_clean_v1.csv"

try:
    df = pd.read_csv(DATA_PATH, keep_default_na=False, na_values=[""])
except Exception:
    df = pd.read_excel(DATA_PATH)

# If raw headers exist instead of cleaned snake_case columns, normalize automatically
if "specimen_geometry" not in df.columns:
    raw = pd.read_excel(DATA_PATH, header=1) if DATA_PATH.endswith(".xlsx") else pd.read_csv(DATA_PATH, header=1)
    df = raw.iloc[:, :27].copy()
    df.columns = [
        "s_no", "specimen_geometry", "l_od_mm", "w_id_mm", "h_mm", "t_mm", "mass_g",
        "material", "filament_diameter_mm", "density_g_cm3", "process",
        "infill_density_pct", "infill_pattern", "layer_height_mm", "wall_thickness_mm",
        "nozzle_diameter_mm", "nozzle_temp_c", "bed_temp_c", "extrusion_width_mm",
        "orientation_deg", "printing_speed_mm_s", "pcf_kn", "displacement_mm",
        "mcf_kn", "ea_j", "sea_j_g", "cfe_pct"
    ]
    df = df[pd.to_numeric(df["s_no"], errors="coerce").notna()].copy()
    df["specimen_geometry"] = df["specimen_geometry"].ffill().str.strip()
    df["material"] = df["material"].astype(str).str.strip().str.upper()
    df["process"] = df["process"].replace({"FFM": "FDM"}).fillna("FDM").astype(str).str.strip().str.upper()
    df["infill_pattern"] = (
        df["infill_pattern"].fillna("None").astype(str).str.strip()
        .replace({"Archemedian Spiral": "Archimedean Spiral", "nan": "None"})
    )

    def parse_num(v):
        if pd.isna(v):
            return np.nan
        s = str(v).strip().replace("≈", "").replace("~", "").replace("°", "")
        s = s.split("±")[0].strip() if "±" in s else s
        try:
            return float(s)
        except ValueError:
            return np.nan

    for c in [
        "l_od_mm", "w_id_mm", "h_mm", "t_mm", "mass_g", "density_g_cm3",
        "infill_density_pct", "layer_height_mm", "wall_thickness_mm",
        "nozzle_diameter_mm", "nozzle_temp_c", "bed_temp_c", "extrusion_width_mm",
        "orientation_deg", "printing_speed_mm_s", "pcf_kn", "displacement_mm",
        "mcf_kn", "ea_j", "sea_j_g", "cfe_pct"
    ]:
        df[c] = df[c].apply(parse_num)

    df.loc[df["cfe_pct"] <= 1.0, "cfe_pct"] *= 100.0
    df.loc[df["infill_pattern"] == "None", "infill_density_pct"] = df.loc[
        df["infill_pattern"] == "None", "infill_density_pct"
    ].fillna(0.0)
    df = df.dropna(subset=["pcf_kn"]).reset_index(drop=True)

df["infill_pattern"] = df["infill_pattern"].fillna("None").astype(str)

cat_features = ["specimen_geometry", "material", "process", "infill_pattern"]
num_features = [
    "l_od_mm", "w_id_mm", "h_mm", "t_mm", "mass_g",
    "density_g_cm3", "infill_density_pct", "layer_height_mm",
    "wall_thickness_mm", "nozzle_diameter_mm", "nozzle_temp_c",
    "bed_temp_c", "extrusion_width_mm", "orientation_deg",
    "printing_speed_mm_s", "displacement_mm"
]
targets = ["pcf_kn", "mcf_kn", "ea_j", "sea_j_g", "cfe_pct"]

if "config_id" not in df.columns:
    df["config_id"] = df[cat_features + num_features].apply(
        lambda r: hashlib.md5("|".join(str(x) for x in r).encode()).hexdigest()[:8], axis=1
    )

X = df[cat_features + num_features]
y = df[targets]
groups = df["config_id"]
# 2. Preprocessors: native NaN handling for XGBoost vs median+indicator for sklearn trees
xgb_prep = ColumnTransformer([
    ("num", "passthrough", num_features),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_features),
])

sklearn_prep = ColumnTransformer([
    ("num", SimpleImputer(strategy="median", add_indicator=True), num_features),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_features),
])

models = {
    "XGBoost": Pipeline([
        ("prep", xgb_prep),
        ("reg", MultiOutputRegressor(XGBRegressor(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=-1,
            random_state=42,
        )))
    ]),
    "RandomForest": Pipeline([
        ("prep", sklearn_prep),
        ("reg", MultiOutputRegressor(RandomForestRegressor(
            n_estimators=300,
            n_jobs=-1,
            random_state=42,
        )))
    ]),
    "ExtraTrees": Pipeline([
        ("prep", sklearn_prep),
        ("reg", MultiOutputRegressor(ExtraTreesRegressor(
            n_estimators=300,
            n_jobs=-1,
            random_state=42,
        )))
    ]),
}

# 3. Leak-free 5-fold GroupKFold Cross-Validation
gkf = GroupKFold(n_splits=5)
results = []

for name, pipe in models.items():
    oof_preds = np.zeros_like(y.values, dtype=float)
    for train_idx, val_idx in gkf.split(X, y, groups):
        pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
        oof_preds[val_idx] = pipe.predict(X.iloc[val_idx])

    for i, target in enumerate(targets):
        results.append({
            "Model": name,
            "Target": target,
            "R2": round(r2_score(y.iloc[:, i], oof_preds[:, i]), 4),
            "RMSE": round(root_mean_squared_error(y.iloc[:, i], oof_preds[:, i]), 3),
            "MAE": round(mean_absolute_error(y.iloc[:, i], oof_preds[:, i]), 3),
        })

res_df = pd.DataFrame(results)
print("\n=== 5-Fold GroupKFold Out-of-Fold Benchmark ===")
print(res_df.pivot(index="Target", columns="Model", values=["R2", "MAE"]).to_string())

# 4. Fit best model on full dataset and save artifact
best_model = models["XGBoost"]
best_model.fit(X, y)
joblib.dump({"model": best_model, "features": cat_features + num_features, "targets": targets}, "xgb_crashworthiness_v1.joblib")
print("\nSaved trained model artifact: xgb_crashworthiness_v1.joblib")