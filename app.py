
import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(
    page_title="Smart Data Cleaning",
    page_icon="🧹",
    layout="wide"
)

# Session State
if "df" not in st.session_state:
    st.session_state.df = None

if "filename" not in st.session_state:
    st.session_state.filename = None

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
st.write("AI-powered Data Cleaning Automation System")

st.divider()

# Dashboard
if page == "Dashboard":

    st.subheader("📊 Overview Dashboard")

    uploaded_file = st.file_uploader(
        "Upload CSV or Excel File",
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
            st.session_state.filename = uploaded_file.name

            st.success("Dataset uploaded successfully!")

        except Exception as e:
            st.error(f"File reading error: {e}")

    df = st.session_state.df

    if df is not None:

        st.write(f"File: {st.session_state.filename}")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Records", df.shape[0])
        col2.metric("Total Columns", df.shape[1])
        col3.metric(
            "Missing Values",
            int(df.isnull().sum().sum())
        )
        col4.metric(
            "Duplicate Rows",
            int(df.duplicated().sum())
        )

        st.subheader("Dataset Preview")
        st.dataframe(df, use_container_width=True)

    else:
        st.info("Upload your dataset to begin analysis.")

# Data Quality Analysis
elif page == "Data Quality":

    st.header("🔍 Data Quality Analysis")

    df = st.session_state.df

    if df is not None:

        # Basic Metrics
        total_rows = df.shape[0]
        total_columns = df.shape[1]
        missing_values = int(df.isnull().sum().sum())
        duplicate_rows = int(df.duplicated().sum())

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Rows", total_rows)
        col2.metric("Total Columns", total_columns)
        col3.metric("Missing Values", missing_values)
        col4.metric("Duplicate Rows", duplicate_rows)

        st.divider()

        # Missing Value Analysis
        st.subheader("1. Missing Value Analysis")

        missing_df = pd.DataFrame({
            "Column": df.columns,
            "Missing Values": df.isnull().sum().values,
            "Missing Percentage": (
                df.isnull().mean().values * 100
            ).round(2)
        })

        st.dataframe(
            missing_df,
            use_container_width=True
        )

        # Duplicate Analysis
        st.subheader("2. Duplicate Record Analysis")

        st.write(
            f"Total duplicate rows: {duplicate_rows}"
        )

        if duplicate_rows > 0:
            st.warning("Duplicate records detected!")

            st.dataframe(
                df[df.duplicated(keep=False)],
                use_container_width=True
            )
        else:
            st.success("No duplicate records found.")

        # Data Type Analysis
        st.subheader("3. Data Type Analysis")

        dtype_df = pd.DataFrame({
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str).values
        })

        st.dataframe(
            dtype_df,
            use_container_width=True
        )

        # Whitespace Analysis
        st.subheader("4. Text Whitespace Analysis")

        whitespace_data = []

        for column in df.select_dtypes(
            include=["object", "string"]
        ).columns:

            count = df[column].apply(
                lambda x: isinstance(x, str)
                and x != x.strip()
            ).sum()

            whitespace_data.append({
                "Column": column,
                "Whitespace Issues": int(count)
            })

        if whitespace_data:
            whitespace_df = pd.DataFrame(
                whitespace_data
            )

            st.dataframe(
                whitespace_df,
                use_container_width=True
            )
        else:
            st.info("No text columns available.")

        # Dataset Summary
        st.subheader("5. Dataset Summary")

        st.dataframe(
            df.describe(include="all").T,
            use_container_width=True
        )

        st.success("Data Quality Analysis Completed!")

    else:
        st.warning(
            "Please upload a dataset in Dashboard first."
        )

# Other Pages
elif page == "Data Cleaning":
    st.header("Automatic Data Cleaning")
    st.info("Coming in Step 6.")

elif page == "Anomaly Detection":
    st.header("Isolation Forest Anomaly Detection")
    st.info("Coming in Step 7.")

elif page == "Visualization":
    st.header("Data Visualization")
    st.info("Coming in Step 8.")

elif page == "NLP Assistant":
    st.header("NLP Data Assistant")
    st.info("Coming in Step 9.")

st.divider()

st.caption(
    "Smart Data Cleaning & Preprocessing Automation System"
)
