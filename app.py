import streamlit as st
import pickle
import numpy as np

# Load scaler and model
with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# Streamlit UI
st.title("Salary Prediction App")

# Example inputs
experience = st.number_input("Years of Experience", min_value=0, max_value=50, value=1)
test_score = st.number_input("Test Score (out of 10)", min_value=0, max_value=10, value=5)
interview_score = st.number_input("Interview Score (out of 10)", min_value=0, max_value=10, value=5)

if st.button("Predict"):
    # Prepare input data
    input_data = np.array([[experience, test_score, interview_score]])
    input_data_scaled = scaler.transform(input_data)

    # Make prediction
    prediction = model.predict(input_data_scaled)[0]

    # Display result
    st.success(f"Yearly | {prediction:.2f}")


