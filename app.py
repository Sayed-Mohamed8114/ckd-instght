from pathlib import Path
import io
import json
import hashlib
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import joblib


ROOT = Path(__file__).resolve().parent
CKD_DATA_PATH = ROOT / "data" / "processed" / "cleaned_ckd.csv"
MODEL_PATH = ROOT / "models" / "best_ckd_model.joblib"
METADATA_PATH = ROOT / "models" / "model_metadata.json"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

REPORT_FILES = [
    "nested_cv_selection_results.csv",
    "nested_cv_fold_selections.csv",
    "nested_cv_fold_metrics.json",
    "nested_cv_selection_frequency.json",
    "model_comparison.csv",
    "historical_holdout_results.csv",
]

MISSING_MARKERS_DEFAULT = "?,NA,N/A,n/a,null,NULL,"


st.set_page_config(
    page_title="CKD Insight | Data Analysis",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)


def initialize_state():
    defaults = {
        "source_df": None,
        "working_df": None,
        "source_name": None,
        "source_hash": None,
        "cleaning_applied": False,
        "generated_chart_html": None,
        "generated_chart_name": None,
        "analysis_report": None,
        "cleaning_log": [],
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def read_uploaded_file(uploaded_file):
    extension = Path(uploaded_file.name).suffix.lower()

    if extension == ".csv":
        try:
            return pd.read_csv(uploaded_file)
        except UnicodeDecodeError:
            uploaded_file.seek(0)
            return pd.read_csv(uploaded_file, encoding="latin-1")

    if extension in [".xlsx", ".xls"]:
        return pd.read_excel(uploaded_file)

    raise ValueError("Unsupported file format.")


def dataframe_to_excel(dataframes):
    buffer = io.BytesIO()

    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for sheet_name, dataframe in dataframes.items():
            safe_name = str(sheet_name)[:31]
            dataframe.to_excel(
                writer,
                sheet_name=safe_name,
                index=False,
            )

    buffer.seek(0)
    return buffer.getvalue()


def missing_report(df):
    result = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": df.isna().sum().values,
        "Missing Percentage": (
            df.isna().mean().values * 100
        ).round(2),
        "Unique Values": df.nunique(dropna=True).values,
    })

    return result.sort_values(
        "Missing Values",
        ascending=False,
    )


def identify_column_types(df):
    numeric = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical = [
        col for col in df.columns
        if col not in numeric
    ]

    return numeric, categorical


def descriptive_statistics(df):
    numeric = df.select_dtypes(include=np.number)

    if numeric.empty:
        return pd.DataFrame()

    return numeric.describe().T.reset_index(
        names="Column"
    )


def build_analysis_table(df):
    rows = []

    for column in df.columns:
        series = df[column]

        row = {
            "Column": column,
            "Data Type": str(series.dtype),
            "Non Null Count": int(series.notna().sum()),
            "Missing Count": int(series.isna().sum()),
            "Missing Percentage": round(
                series.isna().mean() * 100, 2
            ),
            "Unique Values": int(series.nunique()),
        }

        if pd.api.types.is_numeric_dtype(series):
            row.update({
                "Mean": series.mean(),
                "Median": series.median(),
                "Standard Deviation": series.std(),
                "Minimum": series.min(),
                "Maximum": series.max(),
            })
        else:
            mode = series.mode(dropna=True)
            row["Most Frequent"] = (
                str(mode.iloc[0]) if not mode.empty else None
            )

        rows.append(row)

    return pd.DataFrame(rows)


def generate_analysis_report(df, source_name):
    numeric, categorical = identify_column_types(df)
    missing = missing_report(df)
    duplicate_count = int(df.duplicated().sum())

    lines = [
        "# Dataset Analysis Report",
        "",
        f"**Source:** {source_name}",
        f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Dataset Overview",
        f"- Rows: {df.shape[0]:,}",
        f"- Columns: {df.shape[1]:,}",
        f"- Duplicate rows: {duplicate_count:,}",
        f"- Total missing values: {int(df.isna().sum().sum()):,}",
        f"- Numerical columns: {len(numeric)}",
        f"- Categorical columns: {len(categorical)}",
        "",
        "## Numerical Columns",
    ]

    lines.extend([f"- {col}" for col in numeric])

    lines.extend([
        "",
        "## Categorical Columns",
    ])

    lines.extend([f"- {col}" for col in categorical])

    lines.extend([
        "",
        "## Missing Values",
        missing.to_string(index=False),
        "",
        "## Descriptive Statistics",
    ])

    stats = descriptive_statistics(df)

    if not stats.empty:
        lines.append(stats.to_string(index=False))
    else:
        lines.append("No numerical columns available.")

    lines.extend([
        "",
        "## Notes",
        "- This report describes the currently selected dataset.",
        "- Statistical relationships do not establish causation.",
        "- Cleaning decisions should be based on the dataset context.",
    ])

    return "\n".join(lines)


def clean_dataset(
    df,
    markers,
    trim_spaces,
    remove_duplicates,
    fill_numeric,
    fill_categorical,
    numeric_constant,
    categorical_constant,
):
    result = df.copy()
    report = []

    marker_values = [
        value.strip()
        for value in markers.split(",")
        if value.strip()
    ]

    if marker_values:
        result = result.replace(marker_values, np.nan)
        report.append("Replaced configured missing-value markers.")

    if trim_spaces:
        text_columns = result.select_dtypes(
            include=["object", "string"]
        ).columns

        for column in text_columns:
            result[column] = result[column].apply(
                lambda value: value.strip()
                if isinstance(value, str)
                else value
            )

        report.append("Trimmed whitespace from text columns.")

    if remove_duplicates:
        before = len(result)
        result = result.drop_duplicates()
        report.append(
            f"Removed {before - len(result)} duplicate rows."
        )

    numeric_columns, categorical_columns = identify_column_types(
        result
    )

    for column in numeric_columns:
        if result[column].isna().sum() == 0:
            continue

        if fill_numeric == "Median":
            value = result[column].median()
        elif fill_numeric == "Mean":
            value = result[column].mean()
        elif fill_numeric == "Mode":
            mode = result[column].mode(dropna=True)
            value = mode.iloc[0] if not mode.empty else np.nan
        elif fill_numeric == "Constant":
            value = numeric_constant
        else:
            continue

        if pd.notna(value):
            result[column] = result[column].fillna(value)

    for column in categorical_columns:
        if result[column].isna().sum() == 0:
            continue

        if fill_categorical == "Mode":
            mode = result[column].mode(dropna=True)
            value = mode.iloc[0] if not mode.empty else np.nan
        elif fill_categorical == "Constant":
            value = categorical_constant
        else:
            continue

        if pd.notna(value):
            result[column] = result[column].fillna(value)

    report.append("Applied selected missing-value strategies.")

    return result, report


def load_metadata():
    if not METADATA_PATH.exists():
        return {}

    try:
        with open(METADATA_PATH, "r", encoding="utf-8") as file:
            return json.load(file)
    except Exception:
        return {}


def load_ckd_model():
    if not MODEL_PATH.exists():
        return None

    try:
        return joblib.load(MODEL_PATH)
    except Exception as error:
        st.error(f"Could not load CKD model: {error}")
        return None


def get_model_features(model, metadata):
    features = metadata.get("feature_columns")

    if features:
        return features

    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)

    if hasattr(model, "named_steps"):
        for step in model.named_steps.values():
            if hasattr(step, "feature_names_in_"):
                return list(step.feature_names_in_)

    return None


def show_download_button(label, data, filename, mime):
    st.download_button(
        label=label,
        data=data,
        file_name=filename,
        mime=mime,
        use_container_width=True,
    )


def show_kpis(df):
    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Rows", f"{df.shape[0]:,}")
    c2.metric("Columns", f"{df.shape[1]:,}")
    c3.metric(
        "Missing Values",
        f"{int(df.isna().sum().sum()):,}",
    )
    c4.metric(
        "Duplicate Rows",
        f"{int(df.duplicated().sum()):,}",
    )


def load_ckd_reference_dataset():
    if not CKD_DATA_PATH.exists():
        return None

    try:
        return pd.read_csv(CKD_DATA_PATH)
    except Exception as error:
        st.error(f"Could not load CKD dataset: {error}")
        return None


def predict_and_display(model, input_data):
    try:
        prediction = model.predict(input_data)[0]

        st.subheader("Prediction Result")

        prediction_text = str(prediction).strip()

        if prediction_text.lower() in ["ckd", "1", "true"]:
            st.error(f"Model prediction: {prediction_text}")
        elif prediction_text.lower() in ["not ckd", "not_ckd", "0", "false"]:
            st.success(f"Model prediction: {prediction_text}")
        else:
            st.success(f"Model prediction: {prediction_text}")

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_data)[0]

            classes = getattr(
                model,
                "classes_",
                [str(index) for index in range(len(probabilities))],
            )

            probability_df = pd.DataFrame({
                "Class": classes,
                "Probability": probabilities,
            })

            st.subheader("Prediction Probabilities")

            st.dataframe(
                probability_df.style.format({
                    "Probability": "{:.2%}"
                }),
                use_container_width=True,
            )

            fig = px.bar(
                probability_df,
                x="Class",
                y="Probability",
                title="Prediction Probabilities",
                range_y=[0, 1],
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

    except Exception as error:
        st.error(f"Prediction failed: {error}")


def render_ckd_prediction():
    st.title("CKD Prediction")

    st.warning(
        "Educational research application only. "
        "Predictions are not medical diagnoses or treatment recommendations."
    )

    metadata = load_metadata()
    model = load_ckd_model()

    if model is None:
        st.error(
            "CKD model is unavailable. Run train.py successfully first."
        )
        return

    features = get_model_features(model, metadata)

    if not features:
        st.error(
            "Could not identify the model feature columns from the "
            "model or metadata. Check model_metadata.json."
        )
        return

    reference_df = load_ckd_reference_dataset()

    if reference_df is None:
        st.error(
            "The CKD reference dataset was not found. "
            "Expected path: data/processed/cleaned_ckd.csv"
        )
        return

    missing_features = [
        feature for feature in features
        if feature not in reference_df.columns
    ]

    if missing_features:
        st.error(
            "The CKD dataset does not contain all model features: "
            f"{missing_features}"
        )
        return

    prediction_mode = st.radio(
        "Choose prediction method",
        [
            "Predict from Dataset",
            "Manual Prediction",
        ],
        horizontal=True,
    )

    st.divider()

    if prediction_mode == "Predict from Dataset":
        st.subheader("Predict Using an Existing Record")

        st.write(
            "Select a record from the original CKD dataset. "
            "The selected record will be passed to the trained model."
        )

        selected_index = st.selectbox(
            "Select Dataset Record",
            options=reference_df.index.tolist(),
            format_func=lambda index: f"Record {index + 1}",
        )

        selected_record = reference_df.loc[
            [selected_index],
            features,
        ].copy()

        st.subheader("Selected Record Data")

        st.dataframe(
            selected_record,
            use_container_width=True,
        )

        if st.button(
            "Predict Selected Record",
            type="primary",
            use_container_width=True,
        ):
            predict_and_display(model, selected_record)

    elif prediction_mode == "Manual Prediction":
        st.subheader("Manual Patient Data Entry")

        st.write(
            "Enter the feature values manually. "
            "Available categorical values are taken from the CKD dataset."
        )

        numeric_columns, categorical_columns = identify_column_types(
            reference_df[features]
        )

        manual_values = {}

        with st.form("manual_ckd_prediction_form"):
            st.markdown("#### Numerical Features")

            numeric_layout = st.columns(2)

            for index, feature in enumerate(features):
                if feature not in numeric_columns:
                    continue

                with numeric_layout[index % 2]:
                    raw_value = st.text_input(
                        feature,
                        value="",
                        placeholder="Enter a number or leave empty",
                        key=f"manual_numeric_{feature}",
                    )

                    if raw_value.strip() == "":
                        manual_values[feature] = np.nan
                    else:
                        try:
                            manual_values[feature] = float(raw_value)
                        except ValueError:
                            manual_values[feature] = raw_value

            st.markdown("#### Categorical Features")

            categorical_layout = st.columns(2)

            for index, feature in enumerate(features):
                if feature not in categorical_columns:
                    continue

                available_values = (
                    reference_df[feature]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                available_values = sorted(available_values)

                options = ["Missing"] + available_values

                with categorical_layout[index % 2]:
                    selected_value = st.selectbox(
                        feature,
                        options=options,
                        key=f"manual_categorical_{feature}",
                    )

                    manual_values[feature] = (
                        np.nan
                        if selected_value == "Missing"
                        else selected_value
                    )

            predict_button = st.form_submit_button(
                "Predict",
                type="primary",
                use_container_width=True,
            )

        if predict_button:
            invalid_values = [
                feature
                for feature, value in manual_values.items()
                if isinstance(value, str)
                and feature in numeric_columns
            ]

            if invalid_values:
                st.error(
                    "Please enter valid numerical values for: "
                    f"{', '.join(invalid_values)}"
                )
                return

            input_data = pd.DataFrame(
                [manual_values],
                columns=features,
            )

            for feature in numeric_columns:
                input_data[feature] = pd.to_numeric(
                    input_data[feature],
                    errors="coerce",
                )

            st.subheader("Entered Patient Data")

            st.dataframe(
                input_data,
                use_container_width=True,
            )

            predict_and_display(model, input_data)


initialize_state()


with st.sidebar:
    st.title("🩺 CKD Insight")
    st.caption("Data Analysis & Prediction")

    st.divider()
    st.subheader("Dataset Workspace")

    uploaded_file = st.file_uploader(
        "Upload a dataset",
        type=["csv", "xlsx", "xls"],
        help="Upload any CSV or Excel dataset.",
    )

    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        file_hash = hashlib.md5(file_bytes).hexdigest()

        if file_hash != st.session_state.source_hash:
            try:
                uploaded_file.seek(0)
                uploaded_df = read_uploaded_file(uploaded_file)

                st.session_state.source_df = uploaded_df.copy()
                st.session_state.working_df = uploaded_df.copy()
                st.session_state.source_name = uploaded_file.name
                st.session_state.source_hash = file_hash
                st.session_state.cleaning_applied = False
                st.session_state.generated_chart_html = None
                st.session_state.analysis_report = None
                st.session_state.cleaning_log = []

                st.success("Dataset loaded.")

            except Exception as error:
                st.error(f"Could not read dataset: {error}")

    if st.session_state.source_df is None:
        if CKD_DATA_PATH.exists():
            try:
                default_df = pd.read_csv(CKD_DATA_PATH)

                st.session_state.source_df = default_df.copy()
                st.session_state.working_df = default_df.copy()
                st.session_state.source_name = "cleaned_ckd.csv"
                st.session_state.source_hash = "default_ckd"

            except Exception as error:
                st.error(f"Could not load default CKD dataset: {error}")

    st.divider()

    pages = [
        "Dashboard",
        "Data Explorer",
        "Data Quality",
        "Data Cleaning",
        "EDA",
        "Visualization",
        "Export & Reports",
        "CKD Model Evaluation",
        "CKD Prediction",
    ]

    page = st.radio("Navigation", pages)

    st.divider()

    if st.session_state.working_df is not None:
        st.caption(
            f"Active dataset: {st.session_state.source_name}"
        )


if st.session_state.working_df is None:
    st.title("CKD Insight")
    st.info(
        "Upload a CSV or Excel dataset from the sidebar to begin."
    )
    st.stop()


active_df = st.session_state.working_df.copy()
source_df = st.session_state.source_df.copy()


if page == "Dashboard":
    st.title("Dataset Dashboard")

    st.caption(
        f"Currently analyzing: {st.session_state.source_name}"
    )

    show_kpis(active_df)

    numeric_columns, categorical_columns = identify_column_types(
        active_df
    )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Dataset Structure")

        st.write({
            "Numerical columns": len(numeric_columns),
            "Categorical columns": len(categorical_columns),
            "Cleaning applied": st.session_state.cleaning_applied,
        })

    with col2:
        st.subheader("Column Types")

        type_data = pd.DataFrame({
            "Type": ["Numerical", "Categorical"],
            "Count": [
                len(numeric_columns),
                len(categorical_columns),
            ],
        })

        fig = px.pie(
            type_data,
            names="Type",
            values="Count",
            title="Column Type Distribution",
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Dataset Preview")

    st.dataframe(
        active_df.head(10),
        use_container_width=True,
    )


elif page == "Data Explorer":
    st.title("Data Explorer")

    show_kpis(active_df)

    tab1, tab2, tab3 = st.tabs([
        "First Records",
        "Last Records",
        "Schema",
    ])

    with tab1:
        st.dataframe(
            active_df.head(100),
            use_container_width=True,
        )

    with tab2:
        st.dataframe(
            active_df.tail(100),
            use_container_width=True,
        )

    with tab3:
        schema = pd.DataFrame({
            "Column": active_df.columns,
            "Data Type": active_df.dtypes.astype(str).values,
            "Non Null": active_df.notna().sum().values,
            "Unique Values": active_df.nunique().values,
        })

        st.dataframe(
            schema,
            use_container_width=True,
        )


elif page == "Data Quality":
    st.title("Data Quality")

    missing = missing_report(active_df)

    col1, col2 = st.columns(2)

    col1.metric(
        "Missing Cells",
        int(active_df.isna().sum().sum()),
    )

    col2.metric(
        "Duplicate Rows",
        int(active_df.duplicated().sum()),
    )

    st.subheader("Missing Values by Column")

    st.dataframe(
        missing,
        use_container_width=True,
    )

    missing_chart = missing[
        missing["Missing Values"] > 0
    ]

    if not missing_chart.empty:
        fig = px.bar(
            missing_chart,
            x="Column",
            y="Missing Values",
            title="Missing Values per Column",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

    st.subheader("Duplicate Records")

    duplicates = active_df[
        active_df.duplicated(keep=False)
    ]

    if duplicates.empty:
        st.success("No duplicate rows found.")
    else:
        st.dataframe(
            duplicates.head(100),
            use_container_width=True,
        )


elif page == "Data Cleaning":
    st.title("Data Cleaning")

    st.write(
        "Choose the cleaning operations, then apply them to the active dataset."
    )

    with st.form("cleaning_form"):
        markers = st.text_input(
            "Missing-value markers",
            value=MISSING_MARKERS_DEFAULT,
        )

        trim_spaces = st.checkbox(
            "Trim whitespace from text columns",
            value=True,
        )

        remove_duplicates = st.checkbox(
            "Remove duplicate rows",
            value=True,
        )

        st.subheader("Numerical Missing Values")

        fill_numeric = st.selectbox(
            "Numerical strategy",
            [
                "Keep missing",
                "Median",
                "Mean",
                "Mode",
                "Constant",
            ],
        )

        numeric_constant = st.number_input(
            "Numerical constant",
            value=0.0,
        )

        st.subheader("Categorical Missing Values")

        fill_categorical = st.selectbox(
            "Categorical strategy",
            [
                "Keep missing",
                "Mode",
                "Constant",
            ],
        )

        categorical_constant = st.text_input(
            "Categorical constant",
            value="Unknown",
        )

        apply_cleaning = st.form_submit_button(
            "Apply Cleaning",
            type="primary",
            use_container_width=True,
        )

    if apply_cleaning:
        try:
            cleaned, cleaning_log = clean_dataset(
                source_df,
                markers,
                trim_spaces,
                remove_duplicates,
                fill_numeric,
                fill_categorical,
                numeric_constant,
                categorical_constant,
            )

            st.session_state.working_df = cleaned
            st.session_state.cleaning_applied = True
            st.session_state.cleaning_log = cleaning_log
            st.session_state.generated_chart_html = None

            st.success("Cleaning applied successfully.")
            st.rerun()

        except Exception as error:
            st.error(f"Cleaning failed: {error}")

    if st.session_state.cleaning_applied:
        st.subheader("Cleaning Results")

        for item in st.session_state.get("cleaning_log", []):
            st.write(f"- {item}")

        st.dataframe(
            st.session_state.working_df.head(50),
            use_container_width=True,
        )

        if st.button("Restore Original Dataset"):
            st.session_state.working_df = source_df.copy()
            st.session_state.cleaning_applied = False
            st.session_state.cleaning_log = []
            st.rerun()


elif page == "EDA":
    st.title("Exploratory Data Analysis")

    numeric_columns, categorical_columns = identify_column_types(
        active_df
    )

    st.subheader("Descriptive Statistics")

    stats = descriptive_statistics(active_df)

    if stats.empty:
        st.info("No numerical columns available.")
    else:
        st.dataframe(
            stats,
            use_container_width=True,
        )

    st.subheader("Categorical Frequency Analysis")

    if categorical_columns:
        selected_category = st.selectbox(
            "Select categorical column",
            categorical_columns,
        )

        frequency = (
            active_df[selected_category]
            .value_counts(dropna=False)
            .rename_axis("Value")
            .reset_index(name="Count")
        )

        st.dataframe(
            frequency,
            use_container_width=True,
        )

        fig = px.bar(
            frequency.head(30),
            x="Value",
            y="Count",
            title=f"Frequency Distribution: {selected_category}",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

    st.subheader("Group Analysis")

    if len(active_df.columns) >= 2:
        group_column = st.selectbox(
            "Group by",
            active_df.columns.tolist(),
            key="eda_group",
        )

        numeric_for_group = [
            col for col in numeric_columns
            if col != group_column
        ]

        if numeric_for_group:
            value_column = st.selectbox(
                "Numerical column",
                numeric_for_group,
                key="eda_value",
            )

            grouped = (
                active_df.groupby(
                    group_column,
                    dropna=False,
                )[value_column]
                .agg(["count", "mean", "median", "std", "min", "max"])
                .reset_index()
            )

            st.dataframe(
                grouped,
                use_container_width=True,
            )

    st.subheader("Correlation Matrix")

    if len(numeric_columns) >= 2:
        correlation = active_df[numeric_columns].corr()

        fig = px.imshow(
            correlation,
            text_auto=".2f",
            aspect="auto",
            title="Numerical Feature Correlation",
            color_continuous_scale="RdBu_r",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )
    else:
        st.info("At least two numerical columns are required.")


elif page == "Visualization":
    st.title("Interactive Visualization")

    numeric_columns, categorical_columns = identify_column_types(
        active_df
    )

    chart_type = st.selectbox(
        "Visualization Type",
        [
            "Histogram",
            "Bar Chart",
            "Pie Chart",
            "Box Plot",
            "Scatter Plot",
            "Line Chart",
            "Correlation Heatmap",
        ],
    )

    fig = None

    if chart_type == "Histogram":
        if numeric_columns:
            column = st.selectbox(
                "Column",
                numeric_columns,
            )

            fig = px.histogram(
                active_df,
                x=column,
                title=f"Distribution of {column}",
            )

    elif chart_type in ["Bar Chart", "Pie Chart"]:
        column = st.selectbox(
            "Category Column",
            active_df.columns.tolist(),
        )

        counts = (
            active_df[column]
            .value_counts(dropna=False)
            .head(50)
            .rename_axis("Value")
            .reset_index(name="Count")
        )

        if chart_type == "Bar Chart":
            fig = px.bar(
                counts,
                x="Value",
                y="Count",
                title=f"Distribution of {column}",
            )
        else:
            fig = px.pie(
                counts,
                names="Value",
                values="Count",
                title=f"Distribution of {column}",
            )

    elif chart_type == "Box Plot":
        if numeric_columns:
            column = st.selectbox(
                "Numerical Column",
                numeric_columns,
            )

            category = st.selectbox(
                "Optional Group",
                ["None"] + categorical_columns,
            )

            fig = px.box(
                active_df,
                x=None if category == "None" else category,
                y=column,
                title=f"Box Plot: {column}",
            )

    elif chart_type in ["Scatter Plot", "Line Chart"]:
        if len(numeric_columns) >= 2:
            x_column = st.selectbox(
                "X Axis",
                numeric_columns,
                key="chart_x",
            )

            y_column = st.selectbox(
                "Y Axis",
                [
                    col for col in numeric_columns
                    if col != x_column
                ],
                key="chart_y",
            )

            color_column = st.selectbox(
                "Optional Color",
                ["None"] + categorical_columns,
            )

            color = (
                None if color_column == "None"
                else color_column
            )

            if chart_type == "Scatter Plot":
                fig = px.scatter(
                    active_df,
                    x=x_column,
                    y=y_column,
                    color=color,
                    title=f"{y_column} vs {x_column}",
                )
            else:
                fig = px.line(
                    active_df,
                    x=x_column,
                    y=y_column,
                    color=color,
                    title=f"{y_column} over {x_column}",
                )

    elif chart_type == "Correlation Heatmap":
        if len(numeric_columns) >= 2:
            correlation = active_df[numeric_columns].corr()

            fig = px.imshow(
                correlation,
                text_auto=".2f",
                aspect="auto",
                title="Correlation Heatmap",
                color_continuous_scale="RdBu_r",
            )

    if fig is not None:
        st.plotly_chart(
            fig,
            use_container_width=True,
        )

        chart_html = fig.to_html(
            full_html=True,
            include_plotlyjs="cdn",
        )

        st.session_state.generated_chart_html = chart_html
        st.session_state.generated_chart_name = (
            f"{chart_type.lower().replace(' ', '_')}.html"
        )

        show_download_button(
            "Download Visualization (HTML)",
            chart_html,
            st.session_state.generated_chart_name,
            "text/html",
        )

    else:
        st.info(
            "This visualization needs suitable columns. "
            "Check the available numerical and categorical columns."
        )


elif page == "Export & Reports":
    st.title("Export & Reports")

    st.subheader("Download Dataset")

    csv_data = active_df.to_csv(
        index=False
    ).encode("utf-8-sig")

    show_download_button(
        "Download Dataset CSV",
        csv_data,
        "cleaned_dataset.csv",
        "text/csv",
    )

    try:
        excel_data = dataframe_to_excel({
            "Dataset": active_df,
            "Missing Values": missing_report(active_df),
            "Analysis": build_analysis_table(active_df),
        })

        show_download_button(
            "Download Dataset & Analysis Excel",
            excel_data,
            "dataset_analysis.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

    except Exception as error:
        st.warning(f"Excel export unavailable: {error}")

    st.divider()

    st.subheader("Export Analysis Results")

    analysis_table = build_analysis_table(active_df)

    analysis_csv = analysis_table.to_csv(
        index=False
    ).encode("utf-8-sig")

    show_download_button(
        "Download Analysis CSV",
        analysis_csv,
        "analysis_results.csv",
        "text/csv",
    )

    st.divider()

    st.subheader("Generate Analysis Report")

    if st.button("Generate Report", type="primary"):
        report = generate_analysis_report(
            active_df,
            st.session_state.source_name,
        )

        st.session_state.analysis_report = report

    if st.session_state.analysis_report:
        st.markdown(
            st.session_state.analysis_report
        )

        show_download_button(
            "Download Analysis Report",
            st.session_state.analysis_report,
            "analysis_report.md",
            "text/markdown",
        )

    st.divider()

    st.subheader("Download Generated Visualization")

    if st.session_state.generated_chart_html:
        show_download_button(
            "Download Last Generated Chart",
            st.session_state.generated_chart_html,
            st.session_state.generated_chart_name or "chart.html",
            "text/html",
        )
    else:
        st.info("Generate a visualization first.")

    st.divider()

    st.subheader("Cleaning Report")

    cleaning_log = st.session_state.get("cleaning_log", [])

    if cleaning_log:
        for item in cleaning_log:
            st.write(f"- {item}")
    else:
        st.info("No cleaning operations have been recorded.")


elif page == "CKD Model Evaluation":
    st.title("CKD Model Evaluation")

    st.warning(
        "These evaluation results belong to the CKD project. "
        "They do not describe the currently uploaded arbitrary dataset."
    )

    st.subheader("Evaluation Reports")

    available_reports = []

    for filename in REPORT_FILES:
        path = REPORTS_DIR / filename

        if path.exists():
            available_reports.append(path)

    if not available_reports:
        st.info("No model evaluation reports were found.")
    else:
        for path in available_reports:
            st.write(f"**{path.name}**")

            mime = (
                "application/json"
                if path.suffix == ".json"
                else "text/csv"
            )

            show_download_button(
                f"Download {path.name}",
                path.read_bytes(),
                path.name,
                mime,
            )

            if path.suffix == ".csv":
                try:
                    report_df = pd.read_csv(path)

                    st.dataframe(
                        report_df,
                        use_container_width=True,
                    )
                except Exception:
                    pass

            if path.name == "historical_holdout_results.csv":
                st.caption(
                    "Historical holdout results are exploratory "
                    "and should not be treated as an unbiased final estimate."
                )

    st.divider()

    st.subheader("Trained CKD Model")

    if MODEL_PATH.exists():
        show_download_button(
            "Download Trained CKD Model",
            MODEL_PATH.read_bytes(),
            MODEL_PATH.name,
            "application/octet-stream",
        )
    else:
        st.warning("Trained model file was not found.")

    if METADATA_PATH.exists():
        show_download_button(
            "Download Model Metadata",
            METADATA_PATH.read_bytes(),
            METADATA_PATH.name,
            "application/json",
        )


elif page == "CKD Prediction":
    render_ckd_prediction()


st.divider()

st.caption(
    "CKD Insight | Academic Data Science Project | "
    "Predictions are not a substitute for professional medical evaluation."
)