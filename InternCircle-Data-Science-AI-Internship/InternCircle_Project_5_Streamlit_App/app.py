
import streamlit as st
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.datasets import load_breast_cancer

# --------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Breast Cancer Prediction",
    page_icon="🔬",
    layout="wide"
)

# --------------------------------
# 2. LOAD TRAINED MODEL
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "decision_tree_model.joblib"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# --------------------------------
# 3. LOAD DATASET INFORMATION
# --------------------------------

@st.cache_data
def load_dataset_info():
    data = load_breast_cancer()
    return data.feature_names, data.target_names, data

feature_names, target_names, dataset = load_dataset_info()

# --------------------------------
# 4. APPLICATION TITLE
# --------------------------------

st.title("🔬 Breast Cancer Prediction System")

st.write(
    "An interactive Machine Learning application "
    "using a Decision Tree Classifier."
)

st.info(
    "This application is an educational demonstration "
    "and must not be used for medical diagnosis."
)

st.divider()

# --------------------------------
# 5. USER INPUT SECTION
# --------------------------------

st.subheader("Enter Tumor Measurements")

st.write(
    "Adjust the values below to generate a prediction."
)

input_values = []

col1, col2, col3 = st.columns(3)

for index, feature in enumerate(feature_names):

    minimum = float(dataset.data[:, index].min())
    maximum = float(dataset.data[:, index].max())
    average = float(dataset.data[:, index].mean())

    step = max((maximum - minimum) / 1000, 0.0001)

    if index % 3 == 0:
        container = col1
    elif index % 3 == 1:
        container = col2
    else:
        container = col3

    with container:
        value = st.slider(
            feature.replace("_", " ").title(),
            min_value=minimum,
            max_value=maximum,
            value=average,
            step=step
        )

    input_values.append(value)

# --------------------------------
# 6. PREDICTION
# --------------------------------

st.divider()

if st.button("Predict Result", type="primary"):

    input_data = pd.DataFrame(
        [input_values],
        columns=feature_names
    )

    prediction = model.predict(input_data)[0]

    probabilities = model.predict_proba(input_data)[0]

    predicted_class = target_names[int(prediction)]

    st.subheader("Prediction Result")

    if predicted_class == "benign":
        st.success("Model Prediction: Benign")
    else:
        st.error("Model Prediction: Malignant")

    st.write("Model class probabilities:")

    probability_data = pd.DataFrame({
        "Class": [
            target_names[int(class_id)]
            for class_id in model.classes_
        ],
        "Probability": probabilities
    })

    st.bar_chart(
        probability_data.set_index("Class")
    )

    # --------------------------------
    # 7. DOWNLOAD PREDICTION
    # --------------------------------

    result = input_data.copy()

    result["Predicted_Result"] = predicted_class

    result["Prediction_Confidence"] = (
        float(np.max(probabilities)) * 100
    )

    csv_data = result.to_csv(index=False)

    st.download_button(
        label="Download Prediction Report",
        data=csv_data,
        file_name="prediction_report.csv",
        mime="text/csv"
    )

st.divider()

st.caption(
    "InternCircle Internship Project 5 | "
    "Machine Learning Interactive Web Application"
)
