
from pathlib import Path
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Delhi Air Quality Intelligence",
    page_icon="🌫️",
    layout="wide",
)

DATA_DIR = Path(__file__).parent / "data"

EXPERIMENTS = [
    "A - Baseline",
    "B - Raw Fire",
    "C - WWAFI",
]

ALGORITHMS = [
    "Ridge Regression",
    "Random Forest",
    "XGBoost",
]

HORIZONS = [
    "target_1day",
    "target_2day",
    "target_3day",
]

# ============================================================
# NORMALIZATION HELPERS
# ============================================================

def clean_key(value):
    """Normalize text for reliable category matching."""
    return re.sub(
        r"[^a-z0-9]+",
        "",
        str(value).strip().lower()
    )

def normalize_algorithm(value):
    key = clean_key(value)

    mapping = {
        "ridge": "Ridge Regression",
        "ridgeregression": "Ridge Regression",
        "randomforest": "Random Forest",
        "rf": "Random Forest",
        "xgboost": "XGBoost",
        "xgb": "XGBoost",
        "persistence": "Persistence",
    }

    return mapping.get(key, str(value).strip())

def normalize_experiment(value):
    key = clean_key(value)

    mapping = {
        "a": "A - Baseline",
        "baseline": "A - Baseline",
        "abaseline": "A - Baseline",
        "b": "B - Raw Fire",
        "rawfire": "B - Raw Fire",
        "brawfire": "B - Raw Fire",
        "c": "C - WWAFI",
        "wwafi": "C - WWAFI",
        "cwwafi": "C - WWAFI",
    }

    return mapping.get(key, str(value).strip())

def normalize_horizon(value):
    key = clean_key(value)

    mapping = {
        "target1day": "target_1day",
        "1day": "target_1day",
        "1": "target_1day",
        "target2day": "target_2day",
        "2day": "target_2day",
        "2": "target_2day",
        "target3day": "target_3day",
        "3day": "target_3day",
        "3": "target_3day",
    }

    return mapping.get(key, str(value).strip())

def format_horizon(value):
    labels = {
        "target_1day": "1-Day Forecast",
        "target_2day": "2-Day Forecast",
        "target_3day": "3-Day Forecast",
    }

    return labels.get(str(value), str(value))

def safe_numeric(df, columns):
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

def validate_columns(df, required, filename):
    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(
            f"{filename} is missing required columns: {missing}. "
            f"Available columns: {list(df.columns)}"
        )

# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data
def load_data():

    required_files = {
        "predictions": "dashboard_predictions.csv",
        "original": "original_model_test_results.csv",
        "retrained": "retrained_model_test_results.csv",
        "fire": "annual_fire_wwafi_analysis.csv",
    }

    for key, filename in required_files.items():
        path = DATA_DIR / filename

        if not path.exists():
            raise FileNotFoundError(
                f"Missing file: data/{filename}"
            )

    predictions = pd.read_csv(
        DATA_DIR / required_files["predictions"]
    )

    original = pd.read_csv(
        DATA_DIR / required_files["original"]
    )

    retrained = pd.read_csv(
        DATA_DIR / required_files["retrained"]
    )

    fire = pd.read_csv(
        DATA_DIR / required_files["fire"]
    )

    # --------------------------------------------------------
    # PERMUTATION IMPORTANCE
    # --------------------------------------------------------

    all_models_path = DATA_DIR / "grouped_permutation_all_models.csv"
    rf_path = DATA_DIR / "grouped_permutation_random_forest.csv"

    permutation_source = None

    if all_models_path.exists():
        permutation = pd.read_csv(all_models_path)
        permutation_source = "all_models"

    elif rf_path.exists():
        permutation = pd.read_csv(rf_path)
        permutation_source = "random_forest"

    else:
        permutation = pd.DataFrame()
        permutation_source = "unavailable"

    # --------------------------------------------------------
    # VALIDATE REQUIRED COLUMNS
    # --------------------------------------------------------

    validate_columns(
        predictions,
        [
            "forecast_date",
            "origin_date",
            "horizon",
            "algorithm",
            "experiment",
            "actual_pm25",
            "predicted_pm25",
        ],
        "dashboard_predictions.csv",
    )

    result_columns = [
        "Target",
        "Experiment",
        "Algorithm",
        "MAE",
        "RMSE",
        "R2",
    ]

    validate_columns(
        original,
        result_columns,
        "original_model_test_results.csv",
    )

    validate_columns(
        retrained,
        result_columns,
        "retrained_model_test_results.csv",
    )

    validate_columns(
        fire,
        [
            "year",
            "fire_detections",
            "total_frp",
            "annual_wwafi_frp",
            "annual_wwafi_count",
            "average_wind_speed",
            "average_wind_alignment",
        ],
        "annual_fire_wwafi_analysis.csv",
    )

    # --------------------------------------------------------
    # NORMALIZE PREDICTIONS
    # --------------------------------------------------------

    predictions["algorithm"] = (
        predictions["algorithm"].apply(normalize_algorithm)
    )

    predictions["experiment"] = (
        predictions["experiment"].apply(normalize_experiment)
    )

    predictions["horizon"] = (
        predictions["horizon"].apply(normalize_horizon)
    )

    predictions["forecast_date"] = pd.to_datetime(
        predictions["forecast_date"],
        errors="coerce",
    )

    predictions["origin_date"] = pd.to_datetime(
        predictions["origin_date"],
        errors="coerce",
    )

    predictions = safe_numeric(
        predictions,
        ["actual_pm25", "predicted_pm25"],
    )

    predictions = predictions.dropna(
        subset=[
            "forecast_date",
            "origin_date",
            "actual_pm25",
            "predicted_pm25",
        ]
    )

    # --------------------------------------------------------
    # NORMALIZE ORIGINAL AND RETRAINED RESULTS
    # --------------------------------------------------------

    for df in [original, retrained]:

        df["Algorithm"] = df["Algorithm"].apply(
            normalize_algorithm
        )

        df["Experiment"] = df["Experiment"].apply(
            normalize_experiment
        )

        df["Target"] = df["Target"].apply(
            normalize_horizon
        )

        safe_numeric(
            df,
            ["MAE", "RMSE", "R2"],
        )

    # --------------------------------------------------------
    # FIRE DATA
    # --------------------------------------------------------

    fire = safe_numeric(
        fire,
        [
            "year",
            "fire_detections",
            "total_frp",
            "average_frp_per_detection",
            "annual_wwafi_frp",
            "annual_wwafi_count",
            "average_wind_speed",
            "average_wind_alignment",
            "fire_change_%",
            "wwafi_frp_change_%",
            "wwafi_count_change_%",
            "mean_frp_per_detection",
        ],
    )

    fire = fire.sort_values("year")

    # --------------------------------------------------------
    # PERMUTATION DATA
    # --------------------------------------------------------

    if not permutation.empty:

        validate_columns(
            permutation,
            [
                "Target",
                "Experiment",
                "Mean_MAE_Increase",
                "Std",
            ],
            (
                "grouped_permutation_all_models.csv"
                if permutation_source == "all_models"
                else "grouped_permutation_random_forest.csv"
            ),
        )

        permutation["Target"] = (
            permutation["Target"].apply(normalize_horizon)
        )

        permutation["Experiment"] = (
            permutation["Experiment"].apply(normalize_experiment)
        )

        # The all-model file must identify the algorithm.
        if permutation_source == "all_models":

            if "Algorithm" not in permutation.columns:
                raise ValueError(
                    "grouped_permutation_all_models.csv must contain "
                    "an 'Algorithm' column. This is necessary to "
                    "separate feature importance by model."
                )

            permutation["Algorithm"] = (
                permutation["Algorithm"].apply(normalize_algorithm)
            )

        # The RF-only file may not have an Algorithm column.
        else:

            if "Algorithm" not in permutation.columns:
                permutation["Algorithm"] = "Random Forest"
            else:
                permutation["Algorithm"] = (
                    permutation["Algorithm"].apply(normalize_algorithm)
                )

        permutation = safe_numeric(
            permutation,
            [
                "Baseline_MAE",
                "Mean_MAE_Increase",
                "Std",
            ],
        )

    return {
        "predictions": predictions,
        "original": original,
        "retrained": retrained,
        "fire": fire,
        "permutation": permutation,
        "permutation_source": permutation_source,
    }

# ============================================================
# GENERAL HELPERS
# ============================================================

def get_ml_results(df):
    return df[
        df["Algorithm"].isin(ALGORITHMS)
        & df["Experiment"].isin(EXPERIMENTS)
        & df["Target"].isin(HORIZONS)
    ].copy()

def metric_cards(data, label):
    if data.empty:
        st.info(f"No data available for {label}.")
        return

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric(
            "Average MAE",
            f"{data['MAE'].mean():.2f}",
        )

    with c2:
        st.metric(
            "Average RMSE",
            f"{data['RMSE'].mean():.2f}",
        )

    with c3:
        st.metric(
            "Average R²",
            f"{data['R2'].mean():.3f}",
        )

def show_empty_message(df, message):
    if df.empty:
        st.info(message)
        return True
    return False

# ============================================================
# LOAD DATA
# ============================================================

try:
    data = load_data()

except Exception as error:
    st.error("Unable to load the dashboard data.")
    st.exception(error)

    st.markdown(
        """
        **Check your folder structure:**

        ```text
        Delhi_PM25_Dashboard/
        ├── app.py
        ├── requirements.txt
        └── data/
            ├── annual_fire_wwafi_analysis.csv
            ├── dashboard_predictions.csv
            ├── original_model_test_results.csv
            ├── retrained_model_test_results.csv
            ├── grouped_permutation_all_models.csv
            └── grouped_permutation_random_forest.csv
        ```
        """
    )

    st.stop()

predictions = data["predictions"]
original = data["original"]
retrained = data["retrained"]
fire = data["fire"]
permutation = data["permutation"]
permutation_source = data["permutation_source"]

original_ml = get_ml_results(original)
retrained_ml = get_ml_results(retrained)

# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("🌫️ Delhi AQI Intelligence")

st.sidebar.caption(
    "PM2.5 Forecasting and Farm Fire Analysis"
)

page = st.sidebar.radio(
    "Navigate",
    [
        "Overview",
        "Predictions",
        "Model Comparison",
        "Experiment Analysis",
        "Error Analysis",
        "Fire Analysis",
        "Data Diagnostics",
    ],
)

st.sidebar.divider()

st.sidebar.markdown("### Project Information")

st.sidebar.write("**Period:** 2021–2025")
st.sidebar.write("**Forecast:** 1–3 days")
st.sidebar.write("**Models:** Ridge, RF, XGBoost")

st.sidebar.divider()

st.sidebar.caption(
    "Academic AIML project. Forecasts and WWAFI are "
    "experimental analytical outputs, not official AQI warnings."
)

# ============================================================
# PAGE 1: OVERVIEW
# ============================================================

if page == "Overview":

    st.title("Delhi Air Quality Intelligence")
    st.subheader(
        "PM2.5 Forecasting with a Wind-Weighted Farm Fire Index"
    )

    st.markdown(
        """
        This project investigates whether historical PM2.5,
        meteorological conditions, and agricultural fire activity
        can improve short-term PM2.5 forecasting for Delhi.

        Three experimental feature configurations are compared:
        """
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### A - Baseline")
        st.write(
            "Historical pollution and weather-related features."
        )

    with col2:
        st.markdown("### B - Raw Fire")
        st.write(
            "Baseline features plus raw agricultural fire features."
        )

    with col3:
        st.markdown("### C - WWAFI")
        st.write(
            "Baseline features plus a wind-weighted farm fire index."
        )

    st.divider()

    st.header("Project at a Glance")

    total_predictions = len(predictions)

    latest_date = predictions["forecast_date"].max()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Prediction Records",
        f"{total_predictions:,}",
    )

    c2.metric(
        "Years Covered",
        f"{fire['year'].nunique()}",
    )

    c3.metric(
        "Forecast Horizons",
        "1–3 Days",
    )

    c4.metric(
        "Latest Forecast Date",
        latest_date.strftime("%d %b %Y")
        if pd.notna(latest_date)
        else "N/A",
    )

    st.divider()

    st.header("Model Performance")

    st.caption(
        "Retrospective comparison of the lowest-MAE model "
        "configurations on the 2025 test set. This is final "
        "evaluation, not model selection."
    )

    if not show_empty_message(
        retrained_ml,
        "No retrained model results are available.",
    ):

        best_models = (
            retrained_ml.sort_values("MAE")
            .groupby("Target")
            .first()
            .reset_index()
        )

        cols = st.columns(3)

        for i, horizon in enumerate(HORIZONS):

            result = best_models[
                best_models["Target"] == horizon
            ]

            if result.empty:
                continue

            row = result.iloc[0]

            with cols[i]:

                st.markdown(f"**{format_horizon(horizon)}**")

                st.metric(
                    "Lowest MAE",
                    f"{row['MAE']:.2f}",
                )

                st.write(f"Model: {row['Algorithm']}")
                st.write(f"Experiment: {row['Experiment']}")

    st.divider()

    st.header("Historical PM2.5 Predictions")

    available_algorithms = sorted(
        predictions["algorithm"].dropna().unique()
    )

    selected_algorithm = st.selectbox(
        "Select model",
        available_algorithms,
        key="overview_algorithm",
    )

    available_experiments = sorted(
        predictions["experiment"].dropna().unique()
    )

    selected_experiment = st.selectbox(
        "Select experiment",
        available_experiments,
        key="overview_experiment",
    )

    overview_df = predictions[
        (predictions["algorithm"] == selected_algorithm)
        & (predictions["experiment"] == selected_experiment)
        & (predictions["horizon"] == "target_1day")
    ].sort_values("forecast_date")

    if not overview_df.empty:

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=overview_df["forecast_date"],
                y=overview_df["actual_pm25"],
                mode="lines",
                name="Actual PM2.5",
            )
        )

        fig.add_trace(
            go.Scatter(
                x=overview_df["forecast_date"],
                y=overview_df["predicted_pm25"],
                mode="lines",
                name="Predicted PM2.5",
            )
        )

        fig.update_layout(
            title="Actual vs Predicted PM2.5",
            xaxis_title="Date",
            yaxis_title="PM2.5",
            hovermode="x unified",
        )

        st.plotly_chart(fig, use_container_width=True)

    else:
        st.info("No prediction records match this selection.")

    st.divider()

    st.header("Algorithms Used")

    algorithm_cols = st.columns(3)

    algorithm_descriptions = [
        (
            "Ridge Regression",
            "A regularized linear regression model. "
            "It helps identify linear relationships while "
            "reducing the risk of overfitting."
        ),
        (
            "Random Forest",
            "An ensemble of decision trees. It can capture "
            "non-linear patterns and interactions between features."
        ),
        (
            "XGBoost",
            "A gradient-boosting algorithm that builds trees "
            "sequentially to improve prediction performance."
        ),
    ]

    for col, (name, description) in zip(
        algorithm_cols,
        algorithm_descriptions,
    ):

        with col:
            st.markdown(f"### {name}")
            st.write(description)

# ============================================================
# PAGE 2: PREDICTIONS
# ============================================================

elif page == "Predictions":

    st.title("PM2.5 Prediction Explorer")

    st.write(
        "Explore actual and predicted PM2.5 values "
        "for each model, experiment, and forecast horizon."
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        algorithm = st.selectbox(
            "Algorithm",
            sorted(predictions["algorithm"].dropna().unique()),
        )

    with c2:
        experiment = st.selectbox(
            "Experiment",
            EXPERIMENTS,
        )

    with c3:
        horizon = st.selectbox(
            "Forecast Horizon",
            HORIZONS,
            format_func=format_horizon,
        )

    filtered = predictions[
        (predictions["algorithm"] == algorithm)
        & (predictions["experiment"] == experiment)
        & (predictions["horizon"] == horizon)
    ].sort_values("forecast_date")

    if not show_empty_message(
        filtered,
        "No prediction records match the selected filters.",
    ):

        filtered = filtered.copy()

        filtered["error"] = (
            filtered["actual_pm25"]
            - filtered["predicted_pm25"]
        )

        filtered["absolute_error"] = filtered["error"].abs()

        mae = filtered["absolute_error"].mean()

        rmse = np.sqrt(
            (filtered["error"] ** 2).mean()
        )

        ss_res = (
            filtered["error"] ** 2
        ).sum()

        ss_tot = (
            (filtered["actual_pm25"]
             - filtered["actual_pm25"].mean()) ** 2
        ).sum()

        r2 = (
            1 - ss_res / ss_tot
            if ss_tot != 0
            else np.nan
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("MAE", f"{mae:.2f}")
        c2.metric("RMSE", f"{rmse:.2f}")
        c3.metric("R²", f"{r2:.3f}")
        c4.metric("Records", f"{len(filtered):,}")

        st.divider()

        st.subheader("Actual vs Predicted PM2.5")

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=filtered["forecast_date"],
                y=filtered["actual_pm25"],
                mode="lines",
                name="Actual",
            )
        )

        fig.add_trace(
            go.Scatter(
                x=filtered["forecast_date"],
                y=filtered["predicted_pm25"],
                mode="lines",
                name="Predicted",
            )
        )

        fig.update_layout(
            xaxis_title="Forecast Date",
            yaxis_title="PM2.5",
            hovermode="x unified",
        )

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Actual vs Predicted Scatter Plot")

        fig = px.scatter(
            filtered,
            x="actual_pm25",
            y="predicted_pm25",
            trendline="ols",
            title="Prediction Accuracy",
            labels={
                "actual_pm25": "Actual PM2.5",
                "predicted_pm25": "Predicted PM2.5",
            },
        )

        min_val = min(
            filtered["actual_pm25"].min(),
            filtered["predicted_pm25"].min(),
        )

        max_val = max(
            filtered["actual_pm25"].max(),
            filtered["predicted_pm25"].max(),
        )

        fig.add_trace(
            go.Scatter(
                x=[min_val, max_val],
                y=[min_val, max_val],
                mode="lines",
                name="Perfect Prediction",
                line=dict(dash="dash"),
            )
        )

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Prediction Error Distribution")

        fig = px.histogram(
            filtered,
            x="error",
            nbins=40,
            title="Actual - Predicted PM2.5",
        )

        fig.add_vline(
            x=0,
            line_dash="dash",
        )

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Prediction Records")

        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "Download Filtered Predictions",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="filtered_pm25_predictions.csv",
            mime="text/csv",
        )

# ============================================================
# PAGE 3: MODEL COMPARISON
# ============================================================

elif page == "Model Comparison":

    st.title("Model Comparison")

    st.write(
        "Compare Ridge Regression, Random Forest, and XGBoost "
        "across the three experimental feature configurations."
    )

    result_type = st.radio(
        "Select evaluation dataset",
        ["Original Training", "Retrained Training"],
        horizontal=True,
    )

    selected_results = (
        original_ml
        if result_type == "Original Training"
        else retrained_ml
    )

    if not show_empty_message(
        selected_results,
        "No model results are available.",
    ):

        selected_horizon = st.selectbox(
            "Forecast Horizon",
            HORIZONS,
            format_func=format_horizon,
            key="comparison_horizon",
        )

        comparison = selected_results[
            selected_results["Target"] == selected_horizon
        ]

        if not comparison.empty:

            st.subheader("MAE Comparison")

            fig = px.bar(
                comparison,
                x="Experiment",
                y="MAE",
                color="Algorithm",
                barmode="group",
                title="Mean Absolute Error",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

            st.subheader("RMSE Comparison")

            fig = px.bar(
                comparison,
                x="Experiment",
                y="RMSE",
                color="Algorithm",
                barmode="group",
                title="Root Mean Squared Error",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

            st.subheader("R² Comparison")

            fig = px.bar(
                comparison,
                x="Experiment",
                y="R2",
                color="Algorithm",
                barmode="group",
                title="R² Score",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

            st.subheader("Detailed Results")

            st.dataframe(
                comparison.sort_values("MAE"),
                use_container_width=True,
                hide_index=True,
            )

    st.divider()

    st.header("Original vs Retrained Models")

    if not original_ml.empty and not retrained_ml.empty:

        original_compare = original_ml.copy()
        retrained_compare = retrained_ml.copy()

        original_compare["Training Configuration"] = "Original"
        retrained_compare["Training Configuration"] = "Retrained"

        combined = pd.concat(
            [
                original_compare,
                retrained_compare,
            ],
            ignore_index=True,
        )

        st.dataframe(
            combined[
                [
                    "Target",
                    "Algorithm",
                    "Experiment",
                    "Training Configuration",
                    "MAE",
                    "RMSE",
                    "R2",
                ]
            ].sort_values(
                ["Target", "Algorithm", "Experiment",
                 "Training Configuration"]
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            "The original models use the earlier training period. "
            "The retrained models include the additional 2024 "
            "training data. Both are evaluated on 2025."
        )

# ============================================================
# PAGE 4: EXPERIMENT ANALYSIS
# ============================================================

elif page == "Experiment Analysis":

    st.title("Experiment Analysis")

    st.write(
        "Evaluate whether adding raw fire information or "
        "the Wind-Weighted Agricultural Fire Index improves "
        "PM2.5 prediction performance."
    )

    st.subheader("Average Performance by Experiment")

    if not retrained_ml.empty:

        experiment_summary = (
            retrained_ml.groupby("Experiment")[
                ["MAE", "RMSE", "R2"]
            ]
            .mean()
            .reindex(EXPERIMENTS)
            .reset_index()
        )

        c1, c2, c3 = st.columns(3)

        with c1:
            fig = px.bar(
                experiment_summary,
                x="Experiment",
                y="MAE",
                title="Average MAE",
            )
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            fig = px.bar(
                experiment_summary,
                x="Experiment",
                y="RMSE",
                title="Average RMSE",
            )
            st.plotly_chart(fig, use_container_width=True)

        with c3:
            fig = px.bar(
                experiment_summary,
                x="Experiment",
                y="R2",
                title="Average R²",
            )
            st.plotly_chart(fig, use_container_width=True)

        st.dataframe(
            experiment_summary,
            use_container_width=True,
            hide_index=True,
        )

    st.divider()

    st.header("Grouped Permutation Feature Importance")

    if permutation.empty:

        st.warning(
            "No permutation importance file was found. "
            "Add grouped_permutation_all_models.csv to the data folder."
        )

    else:

        if permutation_source == "all_models":
            st.caption(
                "Showing grouped permutation importance for all "
                "available algorithms. Values represent the increase "
                "in validation MAE after shuffling a feature group."
            )

        else:
            st.caption(
                "Showing the Random Forest-only permutation "
                "importance file."
            )

        selected_perm_algorithm = st.selectbox(
            "Select Algorithm",
            sorted(permutation["Algorithm"].dropna().unique()),
            key="permutation_algorithm",
        )

        selected_perm_horizon = st.selectbox(
            "Select Forecast Horizon",
            HORIZONS,
            format_func=format_horizon,
            key="permutation_horizon",
        )

        perm_filtered = permutation[
            (permutation["Algorithm"] == selected_perm_algorithm)
            & (permutation["Target"] == selected_perm_horizon)
        ].copy()

        if not perm_filtered.empty:

            perm_filtered = perm_filtered[
                perm_filtered["Experiment"].isin(
                    ["B - Raw Fire", "C - WWAFI"]
                )
            ]

            fig = px.bar(
                perm_filtered,
                x="Experiment",
                y="Mean_MAE_Increase",
                error_y="Std",
                title=(
                    "Grouped Permutation Importance: "
                    f"{selected_perm_algorithm}"
                ),
                labels={
                    "Mean_MAE_Increase": "Increase in Validation MAE",
                    "Experiment": "Feature Configuration",
                },
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

            st.dataframe(
                perm_filtered.sort_values(
                    "Mean_MAE_Increase",
                    ascending=False,
                ),
                use_container_width=True,
                hide_index=True,
            )

            st.info(
                "A larger MAE increase means the model relied more "
                "on that feature group during this permutation test. "
                "It does not prove that agricultural fires caused "
                "the observed PM2.5 changes."
            )

        else:
            st.info(
                "No permutation results are available for this "
                "algorithm and forecast horizon."
            )

# ============================================================
# PAGE 5: ERROR ANALYSIS
# ============================================================

elif page == "Error Analysis":

    st.title("Model Error Analysis")

    st.write(
        "Compare prediction errors across algorithms, experiments, "
        "and forecast horizons."
    )

    if not show_empty_message(
        retrained_ml,
        "No retrained model results are available.",
    ):

        metric = st.selectbox(
            "Select Metric",
            ["MAE", "RMSE", "R2"],
        )

        horizon = st.selectbox(
            "Forecast Horizon",
            HORIZONS,
            format_func=format_horizon,
            key="error_horizon",
        )

        error_df = retrained_ml[
            retrained_ml["Target"] == horizon
        ]

        if not error_df.empty:

            fig = px.bar(
                error_df,
                x="Algorithm",
                y=metric,
                color="Experiment",
                barmode="group",
                title=f"{metric} by Algorithm and Experiment",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

            st.subheader("Performance Across Forecast Horizons")

            fig = px.line(
                retrained_ml,
                x="Target",
                y=metric,
                color="Algorithm",
                line_dash="Experiment",
                markers=True,
                title=f"{metric} Across 1–3 Day Forecasts",
            )

            fig.update_xaxes(
                categoryorder="array",
                categoryarray=HORIZONS,
                ticktext=[
                    format_horizon(x)
                    for x in HORIZONS
                ],
                tickvals=HORIZONS,
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

            st.subheader("Detailed Error Metrics")

            st.dataframe(
                error_df.sort_values(metric),
                use_container_width=True,
                hide_index=True,
            )

# ============================================================
# PAGE 6: FIRE ANALYSIS
# ============================================================

elif page == "Fire Analysis":

    st.title("Agricultural Fire and WWAFI Analysis")

    st.write(
        "Explore annual agricultural fire detections, fire "
        "radiative power, wind conditions, and the constructed "
        "Wind-Weighted Agricultural Fire Index."
    )

    st.caption(
        "Satellite fire detections are observations from satellite "
        "sensors, not a complete count of every agricultural burning "
        "event."
    )

    if not show_empty_message(
        fire,
        "No annual fire data are available.",
    ):

        c1, c2, c3 = st.columns(3)

        with c1:

            fig = px.line(
                fire,
                x="year",
                y="fire_detections",
                markers=True,
                title="Annual Fire Detections",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

        with c2:

            fig = px.line(
                fire,
                x="year",
                y="total_frp",
                markers=True,
                title="Annual Total FRP",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

        with c3:

            fig = px.line(
                fire,
                x="year",
                y="annual_wwafi_frp",
                markers=True,
                title="Annual WWAFI FRP",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

        st.divider()

        st.header("WWAFI Components")

        c1, c2 = st.columns(2)

        with c1:

            fig = px.line(
                fire,
                x="year",
                y="average_wind_speed",
                markers=True,
                title="Average Wind Speed",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

        with c2:

            fig = px.line(
                fire,
                x="year",
                y="average_wind_alignment",
                markers=True,
                title="Average Wind Alignment",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

        st.subheader("Annual Fire and WWAFI Dataset")

        st.dataframe(
            fire,
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "Download Annual Fire Analysis",
            data=fire.to_csv(index=False).encode("utf-8"),
            file_name="annual_fire_wwafi_analysis.csv",
            mime="text/csv",
        )

        st.info(
            "A decline in satellite detections or FRP should not "
            "automatically be interpreted as an equal decline in "
            "actual crop burning. Detection coverage, satellite "
            "overpasses, cloud conditions, and sensor characteristics "
            "can affect observed values."
        )

# ============================================================
# PAGE 7: DATA DIAGNOSTICS
# ============================================================

elif page == "Data Diagnostics":

    st.title("Data Diagnostics")

    st.write(
        "Inspect the datasets loaded by the dashboard."
    )

    st.header("Dataset Summary")

    summaries = [
        {
            "Dataset": "Dashboard Predictions",
            "Rows": len(predictions),
            "Columns": len(predictions.columns),
        },
        {
            "Dataset": "Original Model Results",
            "Rows": len(original),
            "Columns": len(original.columns),
        },
        {
            "Dataset": "Retrained Model Results",
            "Rows": len(retrained),
            "Columns": len(retrained.columns),
        },
        {
            "Dataset": "Annual Fire Analysis",
            "Rows": len(fire),
            "Columns": len(fire.columns),
        },
        {
            "Dataset": "Permutation Importance",
            "Rows": len(permutation),
            "Columns": len(permutation.columns),
        },
    ]

    st.dataframe(
        pd.DataFrame(summaries),
        use_container_width=True,
        hide_index=True,
    )

    st.divider()

    st.header("Prediction Dataset")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Algorithms",
        predictions["algorithm"].nunique(),
    )

    c2.metric(
        "Experiments",
        predictions["experiment"].nunique(),
    )

    c3.metric(
        "Horizons",
        predictions["horizon"].nunique(),
    )

    st.write("Algorithm categories")
    st.write(sorted(predictions["algorithm"].dropna().unique()))

    st.write("Experiment categories")
    st.write(sorted(predictions["experiment"].dropna().unique()))

    st.write("Forecast horizons")
    st.write(sorted(predictions["horizon"].dropna().unique()))

    st.divider()

    st.header("Missing Values")

    missing_data = pd.DataFrame({
        "Column": predictions.columns,
        "Missing Values": predictions.isna().sum().values,
        "Missing Percentage": (
            predictions.isna().mean().values * 100
        ).round(2),
    })

    st.dataframe(
        missing_data,
        use_container_width=True,
        hide_index=True,
    )

    st.divider()

    st.header("All Dataset Previews")

    with st.expander("Dashboard Predictions"):
        st.dataframe(
            predictions.head(100),
            use_container_width=True,
        )

    with st.expander("Original Model Results"):
        st.dataframe(
            original,
            use_container_width=True,
        )

    with st.expander("Retrained Model Results"):
        st.dataframe(
            retrained,
            use_container_width=True,
        )

    with st.expander("Annual Fire Analysis"):
        st.dataframe(
            fire,
            use_container_width=True,
        )

    with st.expander("Grouped Permutation Importance"):
        st.write(
            f"Loaded source: {permutation_source}"
        )

        st.dataframe(
            permutation,
            use_container_width=True,
        )

# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Delhi PM2.5 Forecasting with a Wind-Weighted Farm Fire Index | "
    "B.Tech AIML Academic Project | 2021–2025"
)