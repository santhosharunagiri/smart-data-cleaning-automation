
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

if "cleaned_df" not in st.session_state:
    st.session_state.cleaned_df = None

if "filename" not in st.session_state:
    st.session_state.filename = None

# Sidebar
with st.sidebar:
    st.title("🧹 Smart Clean")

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

# Header
st.title("Smart Data Cleaning & Preprocessing")
st.write("AI Powered Data Cleaning Automation System")

st.divider()

# Dashboard
if page == "Dashboard":

    st.subheader("📊 Dashboard")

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
            st.session_state.filename = uploaded_file.name

            st.success("Dataset uploaded successfully!")

        except Exception as e:
            st.error(f"Error: {e}")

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

# Data Quality
elif page == "Data Quality":

    st.header("Data Quality Analysis")

    df = st.session_state.df

    if df is not None:

        missing_df = pd.DataFrame({
            "Column": df.columns,
            "Missing Values": df.isnull().sum().values,
            "Missing Percentage": (
                df.isnull().mean().values * 100
            ).round(2)
        })

        st.subheader("Missing Values")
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

# Automatic Data Cleaning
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

        st.dataframe(df.head(10))

        st.divider()

        st.subheader("Cleaning Options")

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

            # Missing Value Treatment
            if missing_method == "Mean / Median / Mode":

                for column in cleaned.columns:

                    if cleaned[column].isnull().any():

                        if pd.api.types.is_numeric_dtype(
                            cleaned[column]
                        ):
                            cleaned[column] = cleaned[
                                column
                            ].fillna(
                                cleaned[column].median()
                            )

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

            # Remove Duplicates
            if duplicate_option:
                cleaned = cleaned.drop_duplicates()

            # Text Cleaning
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

            st.success("Data Cleaning Completed!")

    else:
        st.warning("Upload dataset in Dashboard first.")

    # After Cleaning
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

        st.dataframe(cleaned, use_container_width=True)

        # Before vs After
        st.subheader("Before vs After Comparison")

        original = st.session_state.df

        comparison = pd.DataFrame({
            "Metric": [
                "Total Rows",
                "Missing Values",
                "Duplicate Rows"
            ],
            "Before Cleaning": [
                original.shape[0],
                int(original.isnull().sum().sum()),
                int(original.duplicated().sum())
            ],
            "After Cleaning": [
                cleaned.shape[0],
                int(cleaned.isnull().sum().sum()),
                int(cleaned.duplicated().sum())
            ]
        })

        st.dataframe(comparison, use_container_width=True)

        # Download
        csv = cleaned.to_csv(index=False).encode("utf-8")

        st.download_button(
            "📥 Download Cleaned CSV",
            data=csv,
            file_name="cleaned_dataset.csv",
            mime="text/csv"
        )

# Other Pages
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

st.caption("Smart Data Cleaning Automation System")
