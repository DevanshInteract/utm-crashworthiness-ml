import glob
import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

os.makedirs("plots", exist_ok=True)
import hashlib

candidates = glob.glob("data/*.csv") + glob.glob("data/*.xlsx") + glob.glob("*.csv") + glob.glob("*.xlsx")
if not candidates:
    raise FileNotFoundError("No CSV or Excel dataset found in data/ or the root folder.")

DATA_PATH = candidates[0]
print(f"Loading dataset from: {DATA_PATH}")

try:
    df = pd.read_csv(DATA_PATH, keep_default_na=False, na_values=[""])
except Exception:
    df = pd.read_excel(DATA_PATH)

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
targets = ["pcf_kn", "mcf_kn", "ea_j", "sea_j_g", "cfe_pct"]

if "config_id" not in df.columns:
    df["config_id"] = df[cat_features + num_features].apply(
        lambda r: hashlib.md5("|".join(str(x) for x in r).encode()).hexdigest()[:8],
        axis=1,
    )

X = df[cat_features + num_features]
y = df[targets]
groups = df["config_id"]
X = df[cat_features + num_features]
y = df[targets]
groups = df["config_id"]

et_prep = ColumnTransformer([
    ("num", SimpleImputer(strategy="median", add_indicator=False), num_features),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_features),
])

xgb_prep = ColumnTransformer([
    ("num", "passthrough", num_features),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_features),
])

def make_target_models():
    return {
        "pcf_kn": Pipeline([("prep", et_prep), ("reg", ExtraTreesRegressor(n_estimators=400, random_state=42, n_jobs=-1))]),
        "mcf_kn": Pipeline([("prep", et_prep), ("reg", ExtraTreesRegressor(n_estimators=400, random_state=42, n_jobs=-1))]),
        "ea_j": Pipeline([("prep", et_prep), ("reg", ExtraTreesRegressor(n_estimators=400, random_state=42, n_jobs=-1))]),
        "sea_j_g": Pipeline([("prep", xgb_prep), ("reg", XGBRegressor(n_estimators=250, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1))]),
        "cfe_pct": Pipeline([("prep", xgb_prep), ("reg", XGBRegressor(n_estimators=250, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1))]),
    }

# 1. Out-of-fold evaluation for Champion Ensemble + Physics CFE check
gkf = GroupKFold(n_splits=5)
oof = pd.DataFrame(index=df.index, columns=targets, dtype=float)

for train_idx, val_idx in gkf.split(X, y, groups):
    fold_models = make_target_models()
    for t in targets:
        fold_models[t].fit(X.iloc[train_idx], y[t].iloc[train_idx])
        oof.loc[val_idx, t] = fold_models[t].predict(X.iloc[val_idx])

oof["cfe_physics"] = (oof["mcf_kn"] / oof["pcf_kn"]) * 100.0

print("=== Champion Ensemble Out-of-Fold Metrics ===")
for t in targets:
    print(f"{t:10s} | R2: {r2_score(y[t], oof[t]):.4f} | RMSE: {root_mean_squared_error(y[t], oof[t]):.3f} | MAE: {mean_absolute_error(y[t], oof[t]):.3f}")
print(f"{'cfe_phys':10s} | R2: {r2_score(y['cfe_pct'], oof['cfe_physics']):.4f} | RMSE: {root_mean_squared_error(y['cfe_pct'], oof['cfe_physics']):.3f} | MAE: {mean_absolute_error(y['cfe_pct'], oof['cfe_physics']):.3f}")

# 2. Fit full champion models & save
champion_models = make_target_models()
for t in targets:
    champion_models[t].fit(X, y[t])
joblib.dump({"models": champion_models, "features": cat_features + num_features, "targets": targets}, "crashworthiness_champion_v2.joblib")

# 3. Generate Parity Plots (Actual vs Predicted)
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
axes = axes.flatten()
plot_specs = [
    ("pcf_kn", "Peak Crushing Force (kN)"),
    ("mcf_kn", "Mean Crushing Force (kN)"),
    ("ea_j", "Energy Absorption (J)"),
    ("sea_j_g", "Specific Energy Absorption (J/g)"),
    ("cfe_pct", "CFE Direct (%)"),
    ("cfe_physics", "CFE Physics-Derived (%)"),
]

for idx, (col, title) in enumerate(plot_specs):
    ax = axes[idx]
    actual = y["cfe_pct"] if col == "cfe_physics" else y[col]
    pred = oof[col]
    ax.scatter(actual, pred, alpha=0.75, edgecolors="k", s=45)
    lims = [min(actual.min(), pred.min()), max(actual.max(), pred.max())]
    ax.plot(lims, lims, "r--", lw=1.5, label="Ideal 1:1")
    ax.set_title(f"{title}\nR² = {r2_score(actual, pred):.3f} | MAE = {mean_absolute_error(actual, pred):.2f}")
    ax.set_xlabel("Actual (UTM Test)")
    ax.set_ylabel("Predicted (Surrogate)")
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("plots/parity_plots.png", dpi=300)
print("Saved plots/parity_plots.png")

# 4. Feature Importance for PCF (ExtraTrees) & SEA (XGBoost)
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for idx, (t, title) in enumerate([("pcf_kn", "Top Drivers of PCF (ExtraTrees)"), ("sea_j_g", "Top Drivers of SEA (XGBoost)")]):
    pipe = champion_models[t]
    feat_names = pipe.named_steps["prep"].get_feature_names_out()
    feat_names = [f.replace("num__", "").replace("cat__", "") for f in feat_names]
    importances = pipe.named_steps["reg"].feature_importances_
    top_idx = np.argsort(importances)[-12:]
    axes[idx].barh([feat_names[i] for i in top_idx], importances[top_idx], color="#2b5c8f")
    axes[idx].set_title(title)
    axes[idx].set_xlabel("Relative Importance")
    axes[idx].grid(True, axis="x", alpha=0.3)

plt.tight_layout()
plt.savefig("plots/feature_importance.png", dpi=300)
print("Saved plots/feature_importance.png")