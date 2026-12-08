import os
import pandas as pd
import streamlit as st
from predict import predict_specimen

st.set_page_config(page_title="3D-Printed Crashworthiness Surrogate", layout="wide")
st.title("3D-Printed Crashworthiness AI/ML Surrogate")
st.caption("Target-Specialized Hybrid Ensemble (Extra Trees + XGBoost) • Sub-Millisecond CPU Inference")

tab_single, tab_sweep, tab_plots = st.tabs([
    "Single Specimen Predictor",
    "Parametric Infill Sweeper",
    "Validation & Model Comparison Plots"
])

with tab_single:
    with st.form("specimen_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.subheader("Geometry")
            geom = st.selectbox("Cross-Section Geometry", ["Circular", "Square", "Hexagonal", "Rectangular"])
            l_od = st.number_input("Outer Diameter / Width (mm)", value=40.0, step=1.0)
            w_id = st.number_input("Inner Diameter / Width (mm)", value=20.0, step=1.0)
            h_mm = st.number_input("Specimen Height (mm)", value=60.0, step=1.0)
            t_mm = st.number_input("Wall Thickness (mm)", value=1.2, step=0.1)
            disp = st.number_input("Crush Displacement (mm)", value=42.0, step=1.0)

        with col2:
            st.subheader("Material & Mass")
            mat = st.selectbox("Filament Material", ["PLA", "PLA+", "ABS", "PETG", "CF-PLA"])
            dens_mat = st.number_input("Material Density (g/cm³)", value=1.24, step=0.01)
            mass_g = st.number_input("Specimen Mass (g)", value=31.0, step=0.5)
            proc = st.selectbox("Printing Process", ["FDM"])
            infill_pat = st.selectbox(
                "Infill Pattern",
                ["Honeycomb", "Grid", "Triangle", "Gyroid", "Zigzag", "Archimedean Spiral", "Circular", "Cross", "None"]
            )
            infill_pct = st.slider("Infill Density (%)", min_value=0, max_value=100, value=30, step=5)

        with col3:
            st.subheader("Slicer Parameters")
            layer_h = st.number_input("Layer Height (mm)", value=0.2, step=0.05)
            wall_t = st.number_input("Slicer Wall Thickness (mm)", value=1.2, step=0.1)
            nozzle_d = st.number_input("Nozzle Diameter (mm)", value=0.4, step=0.1)
            nozzle_t = st.number_input("Nozzle Temp (°C)", value=220, step=5)
            bed_t = st.number_input("Bed Temp (°C)", value=55, step=5)
            ext_w = st.number_input("Extrusion Width (mm)", value=0.4, step=0.05)
            orient = st.number_input("Build Orientation (deg)", value=0.0, step=15.0)
            speed = st.number_input("Printing Speed (mm/s)", value=50.0, step=5.0)

        submitted = st.form_submit_button("Run Surrogate Prediction", type="primary", use_container_width=True)

    specs = {
        "specimen_geometry": geom, "l_od_mm": l_od, "w_id_mm": w_id, "h_mm": h_mm,
        "t_mm": t_mm, "mass_g": mass_g, "material": mat, "density_g_cm3": dens_mat,
        "process": proc, "infill_density_pct": float(infill_pct), "infill_pattern": infill_pat,
        "layer_height_mm": layer_h, "wall_thickness_mm": wall_t, "nozzle_diameter_mm": nozzle_d,
        "nozzle_temp_c": nozzle_t, "bed_temp_c": bed_t, "extrusion_width_mm": ext_w,
        "orientation_deg": orient, "printing_speed_mm_s": speed, "displacement_mm": disp,
    }

    if submitted or "last_preds" not in st.session_state:
        st.session_state["last_preds"] = predict_specimen(specs)
        st.session_state["last_specs"] = specs

    preds = st.session_state["last_preds"]
    st.divider()
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Peak Crushing Force (PCF)", f"{preds['pcf_kn']:.2f} kN")
    m2.metric("Mean Crushing Force (MCF)", f"{preds['mcf_kn']:.2f} kN")
    m3.metric("Energy Absorption (EA)", f"{preds['ea_j']:.2f} J")
    m4.metric("Specific Energy Absorption (SEA)", f"{preds['sea_j_g']:.2f} J/g")
    m5.metric("Crushing Force Efficiency (CFE)", f"{preds['cfe_pct']:.2f} %")

with tab_sweep:
    st.subheader("18-Design Virtual Screening Sweep (20% – 40% Infill)")
    base_specs = st.session_state.get("last_specs", specs)
    patterns = ["Honeycomb", "Grid", "Triangle", "Gyroid", "Zigzag", "Archimedean Spiral"]
    sweep_rows = []
    for pat in patterns:
        for d in [20.0, 30.0, 40.0]:
            res = predict_specimen({**base_specs, "infill_pattern": pat, "infill_density_pct": d})
            sweep_rows.append({
                "Infill Pattern": pat,
                "Infill Density (%)": d,
                "PCF (kN)": round(res["pcf_kn"], 2),
                "MCF (kN)": round(res["mcf_kn"], 2),
                "EA (J)": round(res["ea_j"], 2),
                "SEA (J/g)": round(res["sea_j_g"], 2),
                "CFE (%)": round(res["cfe_pct"], 2),
            })
    sweep_df = pd.DataFrame(sweep_rows).sort_values(by="SEA (J/g)", ascending=False)
    st.dataframe(sweep_df, use_container_width=True, hide_index=True)

with tab_plots:
    def find_plot(filenames):
        search_dirs = ["plots", ".", "data", os.path.dirname(os.path.abspath(__file__))]
        for d in search_dirs:
            for fn in filenames:
                p = os.path.join(d, fn)
                if os.path.exists(p):
                    return p
        return None

    parity_path = find_plot(["parity_plots_a4.png", "parity_plots.png"])
    comp_path = find_plot(["model_comparison_5_graphs.png", "model_comparison_5_graphs.jpg"])

    c1, c2 = st.columns(2)
    with c1:
        if parity_path:
            st.image(parity_path, caption="Out-of-Fold Parity Plots (5-Fold GroupKFold)", use_container_width=True)
        else:
            st.warning("Parity plot image not found. Copy `parity_plots_a4.png` into `plots/` or the project root folder.")

    with c2:
        if comp_path:
            st.image(comp_path, caption="Extra Trees vs. XGBoost Variation Comparison", use_container_width=True)
        else:
            st.warning("Model comparison image not found. Copy `model_comparison_5_graphs.png` into `plots/` or the project root folder.")