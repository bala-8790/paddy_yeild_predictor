import joblib
import pandas as pd
import streamlit as st

st.title("Paddy Yield Prediction")

model = joblib.load("paddy_model.pkl")

st.write("Upload a CSV with the 44 input features (or enter values below) to predict **Paddy yield (in Kg)**.")

uploaded_file = st.file_uploader("Upload input CSV", type=["csv"])
if uploaded_file is not None:
    input_df = pd.read_csv(uploaded_file)
    prediction = model.predict(input_df)
    st.subheader("Predicted Paddy Yield (in Kg)")
    st.write(prediction)
