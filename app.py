from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "crashworthiness_champion_v2.joblib"
DATA_PATH = ROOT / "data" / "utm_crashworthiness_clean_v1.csv"
TARGETS = {
    "pcf_kn": ("Peak Crushing Force (kN)", "PCF (kN)"),
    "mcf_kn": ("Mean Crushing Force (kN)", "MCF (kN)"),
    "ea_j": ("Energy Absorption (J)", "EA (J)"),
    "sea_j_g": ("Specific Energy Absorption (J/g)", "SEA (J/g)"),
    "cfe_pct": ("Crushing Force Efficiency (%)", "CFE (%)"),
}
FEATURES = [
    "specimen_geometry",
    "material",
    "process",
    "infill_pattern",
    "l_od_mm",
    "w_id_mm",
    "h_mm",
    "t_mm",
    "mass_g",
    "density_g_cm3",
    "infill_density_pct",
    "layer_height_mm",
    "wall_thickness_mm",
    "nozzle_diameter_mm",
    "nozzle_temp_c",
    "bed_temp_c",
    "extrusion_width_mm",
    "orientation_deg",
    "printing_speed_mm_s",
    "displacement_mm",
]
SOURCE_COLUMNS = {
    "specimen_geometry": "Specimen \nGeometry",
    "l_od_mm": "L / OD (mm)",
    "w_id_mm": "W / ID (mm)",
    "h_mm": "H \n(mm)",
    "t_mm": "t \n(mm)",
    "mass_g": "Mass \n(g)",
    "material": "Material",
    "density_g_cm3": "Density",
    "process": "Process",
    "infill_density_pct": "Infill \nDensity (%)",
    "infill_pattern": "Infill \nPattern",
    "layer_height_mm": "Layer \nheight (mm)",
    "wall_thickness_mm": "Wall \nThickness (mm)",
    "nozzle_diameter_mm": "Nozzle \nDiameter (mm)",
    "nozzle_temp_c": "Nozzle/ Printing/ Extrusion Temperature (°C)",
    "bed_temp_c": "Bed / Baseplate\nTemperature (°C)",
    "extrusion_width_mm": "Extrusion \nWidth",
    "orientation_deg": "Orientation \n(°)",
    "printing_speed_mm_s": "Printing Speed (mm/s)",
    "pcf_kn": "PCF (kN)",
    "displacement_mm": "Displacement \n(mm)",
    "mcf_kn": "MCF (kN)",
    "ea_j": "EA (J)",
    "sea_j_g": "SEA (J/g)",
    "cfe_pct": "CFE (%)",
}

st.set_page_config(
    page_title="Crashworthiness Surrogate",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    :root {
        color-scheme: light;
        --ink: #111827;
        --muted: #64748B;
        --border: #E5E7EB;
        --surface: #FFFFFF;
        --subtle: #F8FAFC;
        --accent: #1E3A8A;
    }
    html, body, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        background: #FFFFFF;
        color: #111827;
    }
    [data-testid="stAppViewContainer"] { background-color: #FFFFFF; }
    .block-container { max-width: 1440px; padding-top: 2rem; }
    h1, h2, h3, p, label, [data-testid="stMarkdownContainer"] {
        color: #111827;
    }
    h1 { letter-spacing: -0.035em; }
    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 10px;
        padding: 1rem 1.1rem;
        min-height: 108px;
    }
    [data-testid="stMetricLabel"] { color: #64748B; }
    [data-testid="stMetricValue"] { color: #111827; }
    [data-testid="stBaseButton-primary"] {
        background: #1E3A8A;
        border-color: #1E3A8A;
        color: #FFFFFF;
    }
    [data-testid="stBaseButton-primary"]:hover {
        background: #1E3A8A;
        border-color: #1E3A8A;
        color: #FFFFFF;
    }
    [data-testid="stTabs"] button[aria-selected="true"] {
        color: #1E3A8A;
        border-bottom-color: #1E3A8A;
    }
    [data-testid="stDataFrame"], [data-testid="stImage"] {
        border: 1px solid #E5E7EB;
        border-radius: 8px;
        overflow: hidden;
    }
    [data-testid="stExpander"] {
        border: 1px solid #E5E7EB;
        border-radius: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifact(path: str) -> dict[str, Any]:
    artifact = joblib.load(path)
    if not isinstance(artifact, dict) or not {"models", "features"}.issubset(artifact):
        raise ValueError("The model artifact must contain 'models' and 'features'.")
    if list(artifact["features"]) != FEATURES:
        raise ValueError("The model artifact feature order does not match the expected schema.")
    missing_models = set(TARGETS) - set(artifact["models"])
    if missing_models:
        raise ValueError(f"The model artifact is missing targets: {', '.join(sorted(missing_models))}.")
    return artifact


@st.cache_data
def load_dataset(path: str) -> pd.DataFrame:
    data = pd.read_csv(path)
    if "specimen_geometry" not in data.columns:
        data = pd.read_csv(path, header=1)
        rename = {
            source: target
            for target, source in SOURCE_COLUMNS.items()
            if source in data.columns
        }
        data = data.rename(columns=rename)

    required = set(TARGETS) | {"specimen_geometry", "material", "process", "infill_pattern"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"The dataset is missing required columns: {', '.join(sorted(missing))}.")

    serial_column = next(
        (column for column in ("s_no", "S.No.", "Unnamed: 0") if column in data.columns),
        None,
    )
    if serial_column:
        data = data.loc[pd.to_numeric(data[serial_column], errors="coerce").notna()].copy()

    for column in set(TARGETS) | set(FEATURES) - {
        "specimen_geometry",
        "material",
        "process",
        "infill_pattern",
    }:
        if column in data:
            data[column] = pd.to_numeric(data[column], errors="coerce")

    for column in ("specimen_geometry", "material", "process", "infill_pattern"):
        if column in data:
            data[column] = data[column].astype("string").str.strip()
    data["process"] = data["process"].replace({"FFM": "FDM"})
    data["infill_pattern"] = data["infill_pattern"].replace(
        {"Archemedian Spiral": "Archimedean Spiral"}
    )
    return data


def predict_rows(artifact: dict[str, Any], rows: pd.DataFrame) -> pd.DataFrame:
    inputs = rows.reindex(columns=artifact["features"])
    for column in FEATURES[4:]:
        inputs[column] = pd.to_numeric(inputs[column], errors="coerce")
    predictions = {
        target: np.asarray(model.predict(inputs), dtype=float).reshape(-1)
        for target, model in artifact["models"].items()
    }
    result = pd.DataFrame(predictions, index=rows.index)
    result["cfe_pct"] = result["cfe_pct"].clip(0.0, 100.0)
    return result


def numeric_input(
    label: str,
    key: str,
    value: float,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    step: float = 0.1,
    optional: bool = False,
) -> float | None:
    if optional:
        provided = st.checkbox(f"Provide {label.lower()}", value=True, key=f"{key}_enabled")
        if not provided:
            return None
    return st.number_input(
        label,
        min_value=min_value,
        max_value=max_value,
        value=value,
        step=step,
        key=key,
    )


def category_options(data: pd.DataFrame, column: str, defaults: list[str]) -> list[str]:
    observed = data[column].dropna().astype(str).unique().tolist()
    return sorted(set(observed) | set(defaults))


def build_input_form(data: pd.DataFrame) -> dict[str, Any] | None:
    geometries = category_options(data, "specimen_geometry", ["Circular"])
    materials = category_options(data, "material", ["PLA"])
    processes = category_options(data, "process", ["FDM"])
    patterns = category_options(
        data,
        "infill_pattern",
        ["Honeycomb", "Gyroid", "Grid", "Triangle", "Zigzag"],
    )

    values: dict[str, Any] = {}
    with st.form("single_specimen_form"):
        st.subheader("Geometry & Dimensions")
        col_a, col_b = st.columns(2)
        with col_a:
            values["specimen_geometry"] = st.selectbox(
                "Specimen geometry", geometries, index=geometries.index("Circular")
            )
            values["l_od_mm"] = numeric_input("Outer diameter / length (mm)", "single_od", 40.0, min_value=0.0)
            values["w_id_mm"] = numeric_input(
                "Inner diameter / width (mm)", "single_id", 20.0, min_value=0.0, optional=True
            )
        with col_b:
            values["h_mm"] = numeric_input("Height (mm)", "single_height", 60.0, min_value=0.0)
            values["t_mm"] = numeric_input("Wall thickness (mm)", "single_thickness", 1.2, min_value=0.0)
            values["displacement_mm"] = numeric_input(
                "Displacement (mm)", "single_displacement", 42.0, min_value=0.0
            )

        st.subheader("Material Properties")
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            values["material"] = st.selectbox(
                "Material", materials, index=materials.index("PLA")
            )
        with col_b:
            values["mass_g"] = numeric_input("Mass (g)", "single_mass", 31.0, min_value=0.0)
        with col_c:
            values["density_g_cm3"] = numeric_input(
                "Material density (g/cm³)", "single_density", 1.24, min_value=0.0
            )

        st.subheader("3D Printing Slicer Parameters")
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            values["process"] = st.selectbox("Printing process", processes)
            values["infill_pattern"] = st.selectbox(
                "Infill pattern", patterns, index=patterns.index("Honeycomb")
            )
            values["infill_density_pct"] = numeric_input(
                "Infill density (%)", "single_infill_density", 30.0, min_value=0.0, max_value=100.0
            )
            values["layer_height_mm"] = numeric_input(
                "Layer height (mm)", "single_layer_height", 0.2, min_value=0.0
            )
        with col_b:
            values["wall_thickness_mm"] = numeric_input(
                "Slicer wall thickness (mm)", "single_wall", 1.2, min_value=0.0, optional=True
            )
            values["nozzle_diameter_mm"] = numeric_input(
                "Nozzle diameter (mm)", "single_nozzle", 0.4, min_value=0.0
            )
            values["nozzle_temp_c"] = numeric_input(
                "Nozzle temperature (°C)", "single_nozzle_temp", 220.0, step=1.0
            )
            values["bed_temp_c"] = numeric_input(
                "Bed temperature (°C)", "single_bed_temp", 55.0, step=1.0
            )
        with col_c:
            values["extrusion_width_mm"] = numeric_input(
                "Extrusion width (mm)", "single_extrusion_width", 0.4, min_value=0.0, optional=True
            )
            values["orientation_deg"] = numeric_input(
                "Orientation (°)", "single_orientation", 0.0, step=1.0, optional=True
            )
            values["printing_speed_mm_s"] = numeric_input(
                "Printing speed (mm/s)", "single_print_speed", 50.0, min_value=0.0, optional=True
            )
        submitted = st.form_submit_button("Predict specimen", type="primary", width="stretch")
    return values if submitted else None


def metric_cards(prediction: pd.Series) -> None:
    target_keys = list(TARGETS)
    for start in (0, 3):
        columns = st.columns(3 if start == 0 else 2)
        for column, target in zip(columns, target_keys[start : start + 3]):
            with column:
                suffix = "%" if target == "cfe_pct" else ""
                st.metric(TARGETS[target][0], f"{prediction[target]:,.2f}{suffix}")


def plot_median_comparison(prediction: pd.Series, medians: pd.Series) -> None:
    labels = [TARGETS[target][0] for target in TARGETS]
    ratios = [
        prediction[target] / medians[target] if pd.notna(medians[target]) and medians[target] else np.nan
        for target in TARGETS
    ]
    positions = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9, 3.8))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.barh(positions, ratios, color="#1E3A8A", height=0.55, label="Predicted / median")
    ax.axvline(1.0, color="#94A3B8", linewidth=1.2, linestyle="--", label="Dataset median")
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Predicted value relative to dataset median")
    ax.grid(axis="x", color="#E5E7EB", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#E5E7EB")
    ax.tick_params(axis="y", length=0, colors="#111827")
    ax.tick_params(axis="x", colors="#64748B")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def single_specimen_tab(artifact: dict[str, Any], data: pd.DataFrame) -> None:
    left, right = st.columns([1.08, 0.92], gap="large")
    with left:
        st.subheader("Specimen inputs")
        submitted_values = build_input_form(data)
    with right:
        st.subheader("Predicted performance")
        if submitted_values is None and "single_prediction" not in st.session_state:
            st.info("Enter the specimen settings and select Predict specimen to view results.")
            return
        if submitted_values is not None:
            row = {feature: np.nan for feature in artifact["features"]}
            row.update(
                {
                    key: np.nan if value is None else value
                    for key, value in submitted_values.items()
                }
            )
            result = predict_rows(artifact, pd.DataFrame([row])).iloc[0]
            st.session_state["single_prediction"] = result
        prediction = st.session_state["single_prediction"]
        metric_cards(prediction)
        medians = data[[SOURCE_COLUMNS[target] if SOURCE_COLUMNS[target] in data else target for target in TARGETS]].median(numeric_only=True)
        median_values = pd.Series(
            {
                target: medians.get(
                    SOURCE_COLUMNS[target] if SOURCE_COLUMNS[target] in medians.index else target,
                    np.nan,
                )
                for target in TARGETS
            }
        )
        if median_values.notna().any():
            st.caption("Predictions are shown relative to each target's dataset median.")
            plot_median_comparison(prediction, median_values)
        else:
            st.warning("No numeric target measurements were available for the median comparison.")


def build_sweep_form(data: pd.DataFrame) -> tuple[dict[str, Any] | None, list[str], list[float]]:
    geometries = category_options(data, "specimen_geometry", ["Circular"])
    materials = category_options(data, "material", ["PLA"])
    processes = category_options(data, "process", ["FDM"])
    patterns = category_options(
        data,
        "infill_pattern",
        ["Honeycomb", "Gyroid", "Grid", "Triangle", "Zigzag"],
    )
    with st.form("screener_form"):
        st.subheader("Base specimen")
        a, b, c = st.columns(3)
        with a:
            base: dict[str, Any] = {
                "specimen_geometry": st.selectbox("Geometry", geometries, key="sweep_geometry"),
                "l_od_mm": numeric_input("Outer diameter / length (mm)", "sweep_od", 40.0, min_value=0.0),
                "w_id_mm": numeric_input(
                    "Inner diameter / width (mm)", "sweep_id", 20.0, min_value=0.0, optional=True
                ),
                "h_mm": numeric_input("Height (mm)", "sweep_height", 60.0, min_value=0.0),
                "t_mm": numeric_input("Wall thickness (mm)", "sweep_thickness", 1.2, min_value=0.0),
                "mass_g": numeric_input("Mass (g)", "sweep_mass", 31.0, min_value=0.0),
            }
        with b:
            base.update(
                {
                    "material": st.selectbox("Material", materials, key="sweep_material"),
                    "density_g_cm3": numeric_input(
                        "Material density (g/cm³)", "sweep_density", 1.24, min_value=0.0
                    ),
                    "process": st.selectbox("Printing process", processes, key="sweep_process"),
                    "layer_height_mm": numeric_input(
                        "Layer height (mm)", "sweep_layer_height", 0.2, min_value=0.0
                    ),
                    "wall_thickness_mm": numeric_input(
                        "Slicer wall thickness (mm)", "sweep_wall", 1.2, min_value=0.0, optional=True
                    ),
                    "nozzle_diameter_mm": numeric_input(
                        "Nozzle diameter (mm)", "sweep_nozzle", 0.4, min_value=0.0
                    ),
                }
            )
        with c:
            base.update(
                {
                    "nozzle_temp_c": numeric_input(
                        "Nozzle temperature (°C)", "sweep_nozzle_temp", 220.0, step=1.0
                    ),
                    "bed_temp_c": numeric_input(
                        "Bed temperature (°C)", "sweep_bed_temp", 55.0, step=1.0
                    ),
                    "extrusion_width_mm": numeric_input(
                        "Extrusion width (mm)", "sweep_extrusion_width", 0.4, min_value=0.0, optional=True
                    ),
                    "orientation_deg": numeric_input(
                        "Orientation (°)", "sweep_orientation", 0.0, step=1.0, optional=True
                    ),
                    "printing_speed_mm_s": numeric_input(
                        "Printing speed (mm/s)", "sweep_print_speed", 50.0, min_value=0.0, optional=True
                    ),
                    "displacement_mm": numeric_input(
                        "Displacement (mm)", "sweep_displacement", 42.0, min_value=0.0
                    ),
                }
            )
        st.subheader("Sweep settings")
        selected_patterns = st.multiselect(
            "Infill patterns",
            patterns,
            default=[pattern for pattern in ("Honeycomb", "Gyroid", "Grid") if pattern in patterns],
        )
        density_values = sorted(
            pd.to_numeric(data["infill_density_pct"], errors="coerce").dropna().unique().tolist()
        )
        if not density_values:
            density_values = [10.0, 20.0, 30.0, 40.0, 50.0]
        selected_densities = st.multiselect(
            "Infill densities (%)",
            density_values,
            default=[value for value in (20.0, 30.0, 40.0) if value in density_values],
        )
        submitted = st.form_submit_button("Run design sweep", type="primary", width="stretch")
    return (base if submitted else None), selected_patterns, selected_densities


def screener_tab(artifact: dict[str, Any], data: pd.DataFrame) -> None:
    submitted_base, patterns, densities = build_sweep_form(data)
    if submitted_base is not None:
        if not patterns or not densities:
            st.error("Select at least one infill pattern and one density to run the sweep.")
            return
        candidates = [
            {
                **submitted_base,
                "infill_pattern": pattern,
                "infill_density_pct": density,
            }
            for pattern in patterns
            for density in densities
        ]
        inputs = pd.DataFrame(candidates, columns=artifact["features"])
        predictions = predict_rows(artifact, inputs)
        results = pd.DataFrame(
            {
                "Infill pattern": [row["infill_pattern"] for row in candidates],
                "Infill density (%)": [row["infill_density_pct"] for row in candidates],
                "PCF (kN)": predictions["pcf_kn"].values,
                "MCF (kN)": predictions["mcf_kn"].values,
                "EA (J)": predictions["ea_j"].values,
                "SEA (J/g)": predictions["sea_j_g"].values,
                "CFE (%)": predictions["cfe_pct"].values,
            }
        ).sort_values("SEA (J/g)", ascending=False, ignore_index=True)
        st.session_state["sweep_results"] = results

    results = st.session_state.get("sweep_results")
    if results is None:
        st.info("Choose base specimen settings and sweep options, then select Run design sweep.")
        return

    st.subheader("Screening results")
    st.dataframe(results, width="stretch", hide_index=True)
    st.download_button(
        "Download results as CSV",
        data=results.to_csv(index=False).encode("utf-8"),
        file_name="crashworthiness_design_sweep.csv",
        mime="text/csv",
    )
    st.subheader("SEA and PCF trade-off")
    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.scatter(
        results["PCF (kN)"],
        results["SEA (J/g)"],
        color="#1E3A8A",
        edgecolors="#FFFFFF",
        linewidths=0.6,
        s=65,
    )
    for _, row in results.iterrows():
        ax.annotate(
            f"{row['Infill pattern']}, {row['Infill density (%)']:g}%",
            (row["PCF (kN)"], row["SEA (J/g)"]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
            color="#475569",
        )
    ax.set_xlabel("Peak crushing force (kN)")
    ax.set_ylabel("Specific energy absorption (J/g)")
    ax.grid(color="#E5E7EB", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#E5E7EB")
    ax.tick_params(colors="#64748B")
    fig.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def benchmark_tab() -> None:
    st.subheader("Evaluation figures")
    figure_columns = st.columns(2)
    figures = [
        ("plots/parity_plots.png", "Parity plots"),
        ("plots/feature_importance.png", "Feature importance"),
    ]
    for column, (relative_path, title) in zip(figure_columns, figures):
        with column:
            image_path = ROOT / relative_path
            st.markdown(f"**{title}**")
            if image_path.is_file():
                st.image(str(image_path), width="stretch")
            else:
                st.info(f"{relative_path} is not available.")

    st.subheader("Benchmark results")
    benchmark_path = ROOT / "benchmark_results.csv"
    if benchmark_path.is_file():
        st.dataframe(pd.read_csv(benchmark_path), width="stretch", hide_index=True)
    else:
        st.info("benchmark_results.csv is not present in the workspace root.")


def main() -> None:
    st.title("Crashworthiness Surrogate")
    st.caption("Explore specimen performance and screen design variations using the trained surrogate model.")

    try:
        artifact = load_artifact(str(MODEL_PATH))
        data = load_dataset(str(DATA_PATH))
    except (FileNotFoundError, OSError, ValueError, KeyError) as error:
        st.error(f"Unable to load the model or dataset: {error}")
        st.stop()

    single_tab, screener, benchmark = st.tabs(
        ["Single Specimen Predictor", "Parametric Design Screener", "Model Benchmark & Validation"]
    )
    with single_tab:
        single_specimen_tab(artifact, data)
    with screener:
        screener_tab(artifact, data)
    with benchmark:
        benchmark_tab()


if __name__ == "__main__":
    main()
