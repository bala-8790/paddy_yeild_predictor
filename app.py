import joblib
import pandas as pd
import streamlit as st

# 1. Page Setup & Config
st.set_page_config(
    page_title="Paddy Yield Predictor",
    page_icon="🌾",
    layout="wide",
)

# Load trained pipeline once and cache it for faster reruns
@st.cache_resource
def load_model():
    return joblib.load("paddy_model.pkl")

model = load_model()

# 2. Sidebar Navigation & Checklist
with st.sidebar:
    st.title("🌾 Navigation")
    page = st.radio("Go to:", ["Predict Yield", "About the Model"])

    st.divider()
    st.subheader("CSV Requirements")
    st.markdown(
        """
        - Upload a `.csv` file with the **44 input features**
        - Keep **exact column names** (matching training data)
        - Do **not** include the target column (`Paddy yield(in Kg)`)
        - Avoid missing/blank values
        """
    )

# Main Page Header
st.title("🌾 Paddy Yield Prediction App")
st.caption("Upload farm, soil, and weather data to predict **Paddy yield (in Kg)** instantly.")
st.divider()

# --- PAGE 1: PREDICT YIELD ---
if page == "Predict Yield":
    with st.expander("📂 Upload Input CSV", expanded=True):
        uploaded_file = st.file_uploader(
            "Choose a CSV file containing the 44 input features",
            type=["csv"],
        )

    if uploaded_file is not None:
        try:
            input_df = pd.read_csv(uploaded_file)
        except Exception as e:
            st.error(f"Could not read the CSV file: {e}")
            st.stop()

        # Preview uploaded data
        st.subheader("1. Data Preview")
        st.dataframe(input_df.head(5), use_container_width=True)
        st.caption(f"Loaded **{input_df.shape[0]}** row(s) and **{input_df.shape[1]}** column(s).")

        # Validate columns before predicting
        if hasattr(model, "feature_names_in_"):
            expected_cols = list(model.feature_names_in_)
            missing_cols = [c for c in expected_cols if c not in input_df.columns]
            if missing_cols:
                st.error(f"Missing required column(s): {missing_cols}")
                with st.expander("Compare your CSV columns vs. expected columns"):
                    st.write("**Expected:**", expected_cols)
                    st.write("**Uploaded:**", list(input_df.columns))
                st.stop()
            # Reorder to match exact training column order
            model_input = input_df[expected_cols]
        else:
            model_input = input_df

        # Predict button
        if st.button("🚀 Predict Yield", type="primary"):
            with st.spinner("Running model predictions..."):
                try:
                    predictions = model.predict(model_input)
                except Exception as e:
                    st.error(f"Prediction failed: {e}")
                    st.stop()

            st.success("Predictions generated successfully!")

            # Build results DataFrame
            results_df = input_df.copy()
            results_df["Predicted Paddy Yield (Kg)"] = predictions.round(2)

            # Summary Metric Cards
            st.subheader("2. Prediction Summary")
            col1, col2, col3 = st.columns(3)
            col1.metric("Average Predicted Yield", f"{predictions.mean():,.2f} Kg")
            col2.metric("Highest Predicted Yield", f"{predictions.max():,.2f} Kg")
            col3.metric("Total Rows Predicted", f"{len(predictions)}")

            st.divider()

            # Visual Chart
            st.subheader("3. Yield Comparison Across Rows")
            chart_df = pd.DataFrame(
                {"Predicted Yield (Kg)": predictions},
                index=[f"Row {i+1}" for i in range(len(predictions))],
            )
            st.bar_chart(chart_df)

            # Results Table + Download Button
            st.subheader("4. Detailed Predictions")
            st.dataframe(results_df, use_container_width=True)

            csv_bytes = results_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download Predictions as CSV",
                data=csv_bytes,
                file_name="paddy_yield_predictions.csv",
                mime="text/csv",
            )
    else:
        st.info("Upload a CSV file above to preview your data and generate predictions.")

# --- PAGE 2: ABOUT THE MODEL ---
else:
    st.subheader("About the Model")
    st.write(
        """
        This app uses a trained **scikit-learn Pipeline** (`ColumnTransformer` + regressor)
        saved as `paddy_model.pkl`. When you upload raw, unseen data:
        - Categorical features are encoded automatically using the mappings learned during training.
        - Numerical features are scaled automatically using the training scaler.
        - Predictions are returned directly in **Kg** without needing manual preprocessing.
        """
    )
    if hasattr(model, "feature_names_in_"):
        with st.expander(f"View all {len(model.feature_names_in_)} expected input columns"):
            st.write(list(model.feature_names_in_))
