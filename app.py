
import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer


# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="Smart Data Cleaning",
    page_icon="🧹",
    layout="wide"
)


# -----------------------------------
# DATASET PATH
# -----------------------------------

DATA_PATH = "modules/modules/modules/modules/modules/sample_data/retail_store_sales.csv"


# -----------------------------------
# SESSION STATE
# -----------------------------------

defaults = {
    "df": None,
    "cleaned_df": None,
    "anomaly_df": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# -----------------------------------
# AUTOMATIC DATASET LOADING
# -----------------------------------

if st.session_state.df is None:

    if os.path.exists(DATA_PATH):

        try:
            try:
                df = pd.read_csv(DATA_PATH, encoding="utf-8")
            except UnicodeDecodeError:
                df = pd.read_csv(DATA_PATH, encoding="latin-1")

            st.session_state.df = df

        except Exception as e:
            st.error(f"Dataset loading error: {e}")

    else:
        st.error(
            f"Dataset not found: {DATA_PATH}. "
            "Please check your GitHub sample_data folder "
            "and CSV filename."
        )


# -----------------------------------
# SIDEBAR
# -----------------------------------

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


# -----------------------------------
# HEADER
# -----------------------------------

st.title("Smart Data Cleaning & Preprocessing")

st.write("AI Powered Data Cleaning Automation System")

st.divider()


# Get original dataset
df = st.session_state.df


# ===================================
# DASHBOARD
# ===================================

if page == "Dashboard":

    st.subheader("📊 Overview Dashboard")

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

        st.divider()

        st.subheader("Dataset Preview")

        st.dataframe(
            df,
            use_container_width=True
        )

        st.success("Dataset loaded automatically from GitHub!")

    else:
        st.warning("Dataset could not be loaded.")


# ===================================
# DATA QUALITY
# ===================================

elif page == "Data Quality":

    st.header("🔍 Data Quality Analysis")

    if df is not None:

        missing_df = pd.DataFrame({
            "Column": df.columns,
            "Missing Values": df.isnull().sum().values,
            "Missing Percentage": (
                df.isnull().mean().values * 100
            ).round(2)
        })

        st.subheader("Missing Value Analysis")

        st.dataframe(
            missing_df,
            use_container_width=True
        )

        st.divider()

        st.subheader("Duplicate Rows")

        st.write(int(df.duplicated().sum()))

        st.divider()

        st.subheader("Data Types")

        dtype_df = pd.DataFrame({
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str).values
        })

        st.dataframe(
            dtype_df,
            use_container_width=True
        )

        st.divider()

        st.subheader("Statistical Summary")

        st.dataframe(
            df.describe(include="all").T,
            use_container_width=True
        )

    else:
        st.warning("Dataset not available.")


# ===================================
# DATA CLEANING
# ===================================

elif page == "Data Cleaning":

    st.header("🧹 Automatic Data Cleaning")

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

        st.divider()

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

        if st.button(
            "🚀 Start Automatic Cleaning",
            type="primary"
        ):

            cleaned = df.copy()

            # Missing value treatment

            if missing_method == "Mean / Median / Mode":

                for column in cleaned.columns:

                    if cleaned[column].isnull().any():

                        if pd.api.types.is_numeric_dtype(
                            cleaned[column]
                        ):

                            median_value = cleaned[column].median()

                            if pd.isna(median_value):
                                median_value = 0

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

                            else:

                                cleaned[column] = cleaned[
                                    column
                                ].fillna("Unknown")

            elif missing_method == "Fill with 0":

                cleaned = cleaned.fillna(0)

            elif missing_method == "Drop Missing Rows":

                cleaned = cleaned.dropna()

            # Remove duplicate rows

            if duplicate_option:

                cleaned = cleaned.drop_duplicates()

            # Remove extra spaces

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

        # Display cleaned data

        cleaned = st.session_state.cleaned_df

        if cleaned is not None:

            st.divider()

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

            st.dataframe(
                cleaned,
                use_container_width=True
            )

            # Before vs After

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

            st.dataframe(
                comparison,
                use_container_width=True
            )

            # Download cleaned dataset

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
        st.warning("Dataset not available.")


# ===================================
# ANOMALY DETECTION
# ===================================

elif page == "Anomaly Detection":

    st.header("🤖 Isolation Forest Anomaly Detection")

    data = st.session_state.cleaned_df

    if data is None:
        data = df

    if data is not None:

        st.write(
            "Detect unusual records using Machine Learning."
        )

        numeric_df = data.select_dtypes(
            include=np.number
        )

        if numeric_df.shape[1] == 0:

            st.warning("No numeric columns found.")

        elif len(numeric_df) < 2:

            st.warning("At least 2 records are required.")

        else:

            numeric_df = numeric_df.replace(
                [np.inf, -np.inf],
                np.nan
            )

            numeric_df = numeric_df.loc[
                :,
                numeric_df.nunique(dropna=True) > 1
            ]

            if numeric_df.shape[1] == 0:

                st.warning(
                    "No varying numeric columns available."
                )

            else:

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

                        imputer = SimpleImputer(
                            strategy="median"
                        )

                        X = imputer.fit_transform(numeric_df)

                        model = IsolationForest(
                            n_estimators=100,
                            contamination=contamination,
                            random_state=42
                        )

                        predictions = model.fit_predict(X)

                        results = data.copy()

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

                results = st.session_state.anomaly_df

                if results is not None:

                    anomaly_count = int(
                        (
                            results["Anomaly_Status"] == "Anomaly"
                        ).sum()
                    )

                    normal_count = int(
                        (
                            results["Anomaly_Status"] == "Normal"
                        ).sum()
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

                    fig, ax = plt.subplots()

                    ax.bar(
                        ["Normal", "Anomaly"],
                        [normal_count, anomaly_count]
                    )

                    ax.set_title("Normal vs Anomaly Records")
                    ax.set_ylabel("Number of Records")

                    st.pyplot(fig)
                    plt.close(fig)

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
        st.warning("Dataset not available.")


# ===================================
# VISUALIZATION
# ===================================

elif page == "Visualization":

    st.header("📈 Data Visualization")

    st.write(
        "Explore your dataset using interactive charts."
    )

    data = st.session_state.cleaned_df

    if data is None:
        data = df

    if data is not None:

        numeric_columns = data.select_dtypes(
            include=np.number
        ).columns.tolist()

        categorical_columns = data.select_dtypes(
            include=["object", "category", "string"]
        ).columns.tolist()

        st.divider()

        # Dataset Overview

        st.subheader("1. Dataset Overview")

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Records", len(data))
        col2.metric("Total Columns", len(data.columns))
        col3.metric("Numeric Columns", len(numeric_columns))

        st.divider()

        # Histogram

        st.subheader("2. Numeric Data Distribution")

        if numeric_columns:

            selected_column = st.selectbox(
                "Select Numeric Column",
                numeric_columns,
                key="hist_column"
            )

            fig, ax = plt.subplots(figsize=(9, 4))

            sns.histplot(
                data=data,
                x=selected_column,
                kde=True,
                ax=ax
            )

            ax.set_title(
                f"Distribution of {selected_column}"
            )

            st.pyplot(fig)
            plt.close(fig)

        else:
            st.info("No numeric columns available.")

        st.divider()

        # Bar Chart

        st.subheader("3. Category Analysis")

        if categorical_columns:

            category_column = st.selectbox(
                "Select Category Column",
                categorical_columns,
                key="category_column"
            )

            category_counts = (
                data[category_column]
                .fillna("Missing")
                .astype(str)
                .value_counts()
                .head(15)
            )

            fig, ax = plt.subplots(figsize=(9, 4))

            sns.barplot(
                x=category_counts.index,
                y=category_counts.values,
                ax=ax
            )

            ax.set_title(
                f"Count by {category_column}"
            )

            ax.set_xlabel(category_column)
            ax.set_ylabel("Count")

            plt.xticks(rotation=45)

            st.pyplot(fig)
            plt.close(fig)

        else:
            st.info("No categorical columns available.")

        st.divider()

        # Correlation Heatmap

        st.subheader("4. Correlation Analysis")

        if len(numeric_columns) >= 2:

            correlation = data[
                numeric_columns
            ].corr()

            fig, ax = plt.subplots(figsize=(10, 6))

            sns.heatmap(
                correlation,
                annot=True,
                cmap="coolwarm",
                fmt=".2f",
                ax=ax
            )

            ax.set_title("Correlation Heatmap")

            st.pyplot(fig)
            plt.close(fig)

        else:
            st.info(
                "At least two numeric columns are required."
            )

        st.divider()

        # Box Plot

        st.subheader("5. Outlier Visualization")

        if numeric_columns:

            box_column = st.selectbox(
                "Select Column for Box Plot",
                numeric_columns,
                key="box_column"
            )

            fig, ax = plt.subplots(figsize=(9, 4))

            sns.boxplot(
                x=data[box_column],
                ax=ax
            )

            ax.set_title(
                f"Box Plot - {box_column}"
            )

            st.pyplot(fig)
            plt.close(fig)

        else:
            st.info("No numeric columns available.")

        st.divider()

        # Scatter Plot

        st.subheader("6. Relationship Analysis")

        if len(numeric_columns) >= 2:

            col1, col2 = st.columns(2)

            with col1:

                x_column = st.selectbox(
                    "X Axis",
                    numeric_columns,
                    key="scatter_x"
                )

            with col2:

                y_column = st.selectbox(
                    "Y Axis",
                    numeric_columns,
                    index=1,
                    key="scatter_y"
                )

            fig, ax = plt.subplots(figsize=(9, 4))

            sns.scatterplot(
                data=data,
                x=x_column,
                y=y_column,
                ax=ax
            )

            ax.set_title(
                f"{x_column} vs {y_column}"
            )

            st.pyplot(fig)
            plt.close(fig)

        else:
            st.info(
                "At least two numeric columns are required."
            )

    else:
        st.warning("Dataset not available.")


# ===================================
# NLP ASSISTANT
# ===================================

elif page == "NLP Assistant":

    st.header("🤖 NLP Data Assistant")

    st.info(
        "NLP Assistant features will be added in Step 9."
    )


# -----------------------------------
# FOOTER
# -----------------------------------

st.divider()

st.caption(
    "Smart Data Cleaning & Preprocessing Automation System"
)
