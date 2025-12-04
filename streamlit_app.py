import numpy as np
import joblib
from sklearn.datasets import load_iris
import streamlit as st

# Load model
model = joblib.load("iris_model.pkl")
iris = load_iris()
class_names = iris.target_names

st.title("🌸 Iris Flower Classifier – Streamlit Demo")
st.write("Enter the flower measurements to get the predicted species.")

# Inputs
sepal_length = st.number_input("Sepal length (cm)", min_value=0.0, max_value=10.0, value=5.1)
sepal_width  = st.number_input("Sepal width (cm)",  min_value=0.0, max_value=10.0, value=3.5)
petal_length = st.number_input("Petal length (cm)", min_value=0.0, max_value=10.0, value=1.4)
petal_width  = st.number_input("Petal width (cm)",  min_value=0.0, max_value=10.0, value=0.2)

if st.button("Predict"):
    x = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    pred = model.predict(x)[0]
    prob = model.predict_proba(x)[0]

    st.subheader("Result")
    st.write(f"**Predicted class:** {class_names[pred]}")
    st.write("**Probabilities:**")
    st.write(f"- Setosa: {prob[0]:.3f}")
    st.write(f"- Versicolor: {prob[1]:.3f}")
    st.write(f"- Virginica: {prob[2]:.3f}")
