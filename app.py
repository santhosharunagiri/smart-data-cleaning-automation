
import streamlit as st
import pandas as pd
import numpy as np

# Page Configuration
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

# Custom CSS
st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}

[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e5e7eb;
}

h1 {
    color: #163b65;
}

h2, h3 {
    color: #24558a;
}
</style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.title("🧹 Smart Clean")
    st.caption("AI Data Cleaning System")

    st.divider()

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


# Main Header
st.title("Smart Data Cleaning & Preprocessing")
st.write(
    "Analyze, clean and transform your datasets "
    "with an intelligent automation system."
)

st.divider()


# Dashboard
if page == "Dashboard":

    st.subheader("📊 Overview Dashboard")

    # File Upload
    st.subheader("📁 Upload Your Dataset")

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

            st.success("Dataset uploaded and read successfully!")

        except Exception as e:
            st.error(f"Error reading file: {e}")

    # Retrieve Dataset
    df = st.session_state.df

    if df is not None:

        st.write(
            f"**Uploaded File:** {st.session_state.filename}"
        )

        # Calculate Data Quality Metrics
        total_records = df.shape[0]
        total_columns = df.shape[1]
        missing_values = int(df.isnull().sum().sum())
        duplicate_rows = int(df.duplicated().sum())

        total_cells = df.size

        quality = (
            ((total_cells - missing_values - duplicate_rows * total_columns)
            / total_cells) * 100
            if total_cells > 0 else 100
        )

        quality = max(0, min(100, quality))

        # KPI Cards
        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Records", total_records)
        col2.metric("Total Columns", total_columns)
        col3.metric("Missing Values", missing_values)
        col4.metric("Duplicate Rows", duplicate_rows)

        st.metric(
            "Initial Data Quality Score",
            f"{quality:.1f}%"
        )

        st.divider()

        # Dataset Preview
        st.subheader("📋 Dataset Preview")

        st.dataframe(
            df,
            use_container_width=True,
            height=350
        )

        st.divider()

        # Dataset Information
        st.subheader("📌 Dataset Information")

        col1, col2 = st.columns(2)

        with col1:
            st.write("**Column Names**")
            st.write(list(df.columns))

        with col2:
            st.write("**Data Types**")
            st.write(df.dtypes.astype(str))

        st.divider()

        # Dataset Tabs
        tab1, tab2, tab3 = st.tabs([
            "Data Preview",
            "Missing Values",
            "Summary"
        ])

        with tab1:
            st.dataframe(df.head(10))

        with tab2:
            missing_df = pd.DataFrame({
                "Column": df.columns,
                "Missing Values": df.isnull().sum().values
            })
            st.dataframe(
                missing_df,
                use_container_width=True
            )

        with tab3:
            st.write(df.describe(include="all"))

    else:
        st.info("Please upload a CSV or Excel file to start.")

# Data Quality
elif page == "Data Quality":

    st.header("Data Quality Analysis")

    if st.session_state.df is not None:
        st.dataframe(st.session_state.df)
    else:
        st.warning("Please upload a dataset in Dashboard.")

# Data Cleaning
elif page == "Data Cleaning":
    st.header("Automatic Data Cleaning")
    st.info("Data cleaning features coming soon.")

# Anomaly Detection
elif page == "Anomaly Detection":
    st.header("Isolation Forest Anomaly Detection")
    st.info("Machine learning features coming soon.")

# Visualization
elif page == "Visualization":
    st.header("Data Visualization")
    st.info("Charts and graphs coming soon.")

# NLP Assistant
elif page == "NLP Assistant":
    st.header("🤖 NLP Data Assistant")
    st.info("NLP features coming soon.")

# Footer
st.divider()

st.caption(
    "Smart Data Cleaning & Preprocessing Automation System"
)
