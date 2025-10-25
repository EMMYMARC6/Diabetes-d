import streamlit as st
import pickle
import numpy as np

# Load the saved model
loaded_model = pickle.load(open('diabetes_model.sav', 'rb'))

# Function for prediction
def diabetes_prediction(input_data):
    input_np = np.asarray(input_data).reshape(1, -1)
    prediction = loaded_model.predict(input_np)
    
    if prediction[0] == 0:
        return "✅ The person is **NOT diabetic**"
    else:
        return "⚠️ The person is **DIABETIC**"


# Streamlit UI
st.title("Diabetes Prediction System")
st.write("Enter the patient details below to check diabetes status:")

# Collecting user input with correct order
Pregnancies = st.number_input("Pregnancies", min_value=0)
Glucose = st.number_input("Glucose Level", min_value=0)
BloodPressure = st.number_input("Blood Pressure", min_value=0)
SkinThickness = st.number_input("Skin Thickness", min_value=0)
Insulin = st.number_input("Insulin Level", min_value=0)
BMI = st.number_input("BMI Value", min_value=0.0, format="%.2f")
DiabetesPedigreeFunction = st.number_input("Diabetes Pedigree Function", min_value=0.0, format="%.3f")
Age = st.number_input("Age", min_value=1)

# When Button is clicked
if st.button("Predict Diabetes Result"):
    result = diabetes_prediction([
        Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin,
        BMI, DiabetesPedigreeFunction, Age
    ])
    st.success(result)
