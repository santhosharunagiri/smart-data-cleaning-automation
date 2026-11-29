
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer

st.set_page_config(
    page_title="Smart Data Cleaning",
    page_icon="🧹",
    layout="wide"
)

# Session State
defaults = {
    "df": None,
    "cleaned_df": None,
    "anomaly_df": None,
    "filename": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# Sidebar
with st.sidebar:
    st.title("🧹 Smart Clean")
    st.caption("AI Data Cleaning System")

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Data Quality",
            "Data Cleaning",
            "Anomaly Detection",
            "Visualization",
            "NLP Assistant"
        ]
    )

    st.divider()
    st.info("Python | Pandas | Machine Learning")

# Header
st.title("Smart Data Cleaning & Preprocessing")
st.write("AI Powered Data Cleaning Automation System")
st.divider()

# Dashboard
if page == "Dashboard":

    st.subheader("📊 Overview Dashboard")

    uploaded_file = st.file_uploader(
        "Upload CSV or Excel",
        type=["csv", "xlsx", "xls"]
    )

    if uploaded_file is not None:

        try:
            if uploaded_file.name.endswith(".csv"):
                try:
                    df = pd.read_csv(uploaded_file)
                except UnicodeDecodeError:
                    uploaded_file.seek(0)
                    df = pd.read_csv(
                        uploaded_file,
                        encoding="latin-1"
                    )
            else:
                df = pd.read_excel(uploaded_file)

            st.session_state.df = df
            st.session_state.cleaned_df = None
            st.session_state.anomaly_df = None
            st.session_state.filename = uploaded_file.name

            st.success("Dataset uploaded successfully!")

        except Exception as e:
            st.error(f"File reading error: {e}")

    df = st.session_state.df

    if df is not None:

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Records", df.shape[0])
        col2.metric("Columns", df.shape[1])
        col3.metric(
            "Missing Values",
            int(df.isnull().sum().sum())
        )
        col4.metric(
            "Duplicates",
            int(df.duplicated().sum())
        )

        st.subheader("Dataset Preview")
        st.dataframe(df, use_container_width=True)

    else:
        st.info("Upload your dataset to begin.")

# Data Quality
elif page == "Data Quality":

    st.header("🔍 Data Quality Analysis")

    df = st.session_state.df

    if df is not None:

        missing_df = pd.DataFrame({
            "Column": df.columns,
            "Missing Values": df.isnull().sum().values,
            "Missing Percentage": (
                df.isnull().mean().values * 100
            ).round(2)
        })

        st.subheader("Missing Value Analysis")
        st.dataframe(missing_df, use_container_width=True)

        st.subheader("Duplicate Rows")
        st.write(int(df.duplicated().sum()))

        st.subheader("Data Types")

        dtype_df = pd.DataFrame({
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str).values
        })

        st.dataframe(dtype_df, use_container_width=True)

        st.subheader("Statistical Summary")
        st.dataframe(
            df.describe(include="all").T,
            use_container_width=True
        )

    else:
        st.warning("Upload dataset in Dashboard first.")

# Data Cleaning
elif page == "Data Cleaning":

    st.header("🧹 Automatic Data Cleaning")

    df = st.session_state.df

    if df is not None:

        st.subheader("Before Cleaning")

        col1, col2, col3 = st.columns(3)

        col1.metric("Rows", df.shape[0])
        col2.metric(
            "Missing Values",
            int(df.isnull().sum().sum())
        )
        col3.metric(
            "Duplicates",
            int(df.duplicated().sum())
        )

        missing_method = st.selectbox(
            "Missing Value Treatment",
            [
                "Mean / Median / Mode",
                "Fill with 0",
                "Drop Missing Rows"
            ]
        )

        duplicate_option = st.checkbox(
            "Remove Duplicate Rows",
            value=True
        )

        text_option = st.checkbox(
            "Remove Extra Spaces",
            value=True
        )

        if st.button("🚀 Start Automatic Cleaning"):

            cleaned = df.copy()

            if missing_method == "Mean / Median / Mode":

                for column in cleaned.columns:

                    if cleaned[column].isnull().any():

                        if pd.api.types.is_numeric_dtype(
                            cleaned[column]
                        ):
                            median_value = cleaned[
                                column
                            ].median()

                            cleaned[column] = cleaned[
                                column
                            ].fillna(median_value)

                        else:
                            mode_values = cleaned[
                                column
                            ].mode()

                            if not mode_values.empty:
                                cleaned[column] = cleaned[
                                    column
                                ].fillna(mode_values[0])

            elif missing_method == "Fill with 0":
                cleaned = cleaned.fillna(0)

            elif missing_method == "Drop Missing Rows":
                cleaned = cleaned.dropna()

            if duplicate_option:
                cleaned = cleaned.drop_duplicates()

            if text_option:

                for column in cleaned.select_dtypes(
                    include=["object", "string"]
                ).columns:

                    cleaned[column] = cleaned[
                        column
                    ].apply(
                        lambda x: x.strip()
                        if isinstance(x, str)
                        else x
                    )

            st.session_state.cleaned_df = cleaned
            st.session_state.anomaly_df = None

            st.success("Data Cleaning Completed!")

        cleaned = st.session_state.cleaned_df

        if cleaned is not None:

            st.subheader("After Cleaning")

            col1, col2, col3 = st.columns(3)

            col1.metric("Rows", cleaned.shape[0])
            col2.metric(
                "Missing Values",
                int(cleaned.isnull().sum().sum())
            )
            col3.metric(
                "Duplicates",
                int(cleaned.duplicated().sum())
            )

            st.dataframe(cleaned, use_container_width=True)

            comparison = pd.DataFrame({
                "Metric": [
                    "Total Rows",
                    "Missing Values",
                    "Duplicate Rows"
                ],
                "Before": [
                    df.shape[0],
                    int(df.isnull().sum().sum()),
                    int(df.duplicated().sum())
                ],
                "After": [
                    cleaned.shape[0],
                    int(cleaned.isnull().sum().sum()),
                    int(cleaned.duplicated().sum())
                ]
            })

            st.subheader("Before vs After")
            st.dataframe(comparison, use_container_width=True)

            csv = cleaned.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "📥 Download Cleaned CSV",
                data=csv,
                file_name="cleaned_dataset.csv",
                mime="text/csv"
            )

    else:
        st.warning("Upload dataset in Dashboard first.")

# Isolation Forest Anomaly Detection
elif page == "Anomaly Detection":

    st.header("🤖 Isolation Forest Anomaly Detection")

    df = st.session_state.cleaned_df

    if df is None:
        df = st.session_state.df

    if df is not None:

        st.write(
            "Detect unusual records using Machine Learning."
        )

        numeric_df = df.select_dtypes(
            include=np.number
        )

        if numeric_df.shape[1] == 0:
            st.warning(
                "No numeric columns found. "
                "Isolation Forest requires numeric features."
            )

        elif len(numeric_df) < 2:
            st.warning(
                "At least 2 records are required."
            )

        else:

            # Remove columns without useful variation
            numeric_df = numeric_df.loc[
                :,
                numeric_df.nunique(dropna=True) > 1
            ]

            if numeric_df.shape[1] == 0:
                st.warning(
                    "No varying numeric columns available."
                )

            else:

                st.subheader("Select Model Settings")

                contamination = st.slider(
                    "Expected Anomaly Proportion",
                    min_value=0.01,
                    max_value=0.20,
                    value=0.05,
                    step=0.01
                )

                if st.button(
                    "🚀 Detect Anomalies",
                    type="primary"
                ):

                    try:

                        # Handle missing numeric values
                        imputer = SimpleImputer(
                            strategy="median"
                        )

                        X = imputer.fit_transform(
                            numeric_df
                        )

                        # Train Isolation Forest
                        model = IsolationForest(
                            n_estimators=100,
                            contamination=contamination,
                            random_state=42
                        )

                        predictions = model.fit_predict(X)

                        # Create results
                        results = df.copy()

                        results["Anomaly_Status"] = np.where(
                            predictions == -1,
                            "Anomaly",
                            "Normal"
                        )

                        results["Anomaly_Score"] = (
                            model.decision_function(X)
                        )

                        st.session_state.anomaly_df = results

                        st.success(
                            "Anomaly Detection Completed!"
                        )

                    except Exception as e:
                        st.error(
                            f"Anomaly Detection Error: {e}"
                        )

                # Display Results
                results = st.session_state.anomaly_df

                if results is not None:

                    anomaly_count = int(
                        (results["Anomaly_Status"] == "Anomaly").sum()
                    )

                    normal_count = int(
                        (results["Anomaly_Status"] == "Normal").sum()
                    )

                    st.divider()

                    st.subheader("📊 Detection Results")

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Total Records",
                        len(results)
                    )

                    col2.metric(
                        "Normal Records",
                        normal_count
                    )

                    col3.metric(
                        "Anomalies Detected",
                        anomaly_count
                    )

                    st.subheader("Anomaly Records")

                    anomaly_records = results[
                        results["Anomaly_Status"] == "Anomaly"
                    ]

                    st.dataframe(
                        anomaly_records,
                        use_container_width=True
                    )

                    st.subheader("All Detection Results")

                    st.dataframe(
                        results,
                        use_container_width=True
                    )

                    # Chart
                    fig, ax = plt.subplots()

                    ax.bar(
                        ["Normal", "Anomaly"],
                        [normal_count, anomaly_count]
                    )

                    ax.set_title("Normal vs Anomaly Records")
                    ax.set_ylabel("Number of Records")

                    st.pyplot(fig)
                    plt.close(fig)

                    # Download Report
                    csv = results.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        "📥 Download Anomaly Report",
                        data=csv,
                        file_name="anomaly_report.csv",
                        mime="text/csv"
                    )

    else:
        st.warning(
            "Please upload a dataset in Dashboard first."
        )

# Visualization
elif page == "Visualization":

    st.header("📈 Data Visualization")
    st.info("Visualization features will be added in Step 8.")

# NLP Assistant
elif page == "NLP Assistant":

    st.header("🤖 NLP Data Assistant")
    st.info("NLP features will be added in Step 9.")

st.divider()

st.caption(
    "Smart Data Cleaning & Preprocessing Automation System"
)
