# Rain -> 1 = Rain  ,  0 = No Rain
# X Scaler is saved as Weather_scaler.pkl
# best model saved as model.pkl

import streamlit as st
import joblib
import numpy as np

scaler= joblib.load("Weather_scaler.pkl")
model=joblib.load("model.pkl")

st.title("Rain Prediction App")

st.divider()

st.write("Enter Values and get Predictions!")

st.divider()

MinTemp = st.number_input("Enter Minimum Temp : ",min_value=0, max_value=50, value=20)
MaxTemp = st.number_input("Enter Maximum Temp : ",min_value=0, max_value=50, value=20)
rainfall= st.number_input("Enter Rainfall",min_value=1.0,max_value=50.0,value=10.0)
windgust=st.number_input("Enter Wind Speed",min_value=10,max_value=70,value=35)

st.divider()

predictBtn = st.button("Predict")

if predictBtn:
    X=[MinTemp,MaxTemp,rainfall,windgust]
    X1=np.array(X)
    X_array=scaler.transform([X1])
    prediction= model.predict(X_array)[0]
    prob = model.predict_proba(X_array)
    st.write("Rain probability:",prob[0][1])
    result= "It will Rain" if prediction == 1 else "No Rain"

    st.write("Predicted : ",result)

else:
    st.write("Please enter all values")


