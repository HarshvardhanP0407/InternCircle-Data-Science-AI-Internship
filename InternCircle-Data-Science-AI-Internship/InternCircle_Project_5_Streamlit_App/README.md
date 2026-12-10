
# Breast Cancer Prediction System

## Project Overview
This project is an interactive Machine Learning web application developed using Streamlit and a Decision Tree Classifier.

The application allows users to enter tumor measurement values and receive a model prediction with class probabilities.

## Internship
InternCircle – Data Science & AI Internship

## Project 5
Streamlit / Gradio Interactive ML Web App

## Technologies Used
- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Joblib

## Machine Learning Model
- Algorithm: Decision Tree Classifier
- Dataset: Breast Cancer Wisconsin Dataset
- Library: Scikit-learn

## Features
- Interactive input sliders for 30 features
- Real-time prediction
- Benign and malignant classification labels
- Prediction probability visualization
- Downloadable prediction report in CSV format

## Project Structure

```text
InternCircle_Project_5_Streamlit_App/
│
├── app.py
├── README.md
├── requirements.txt
│
├── models/
│   └── decision_tree_model.joblib
│
└── outputs/
```

## Installation

Install the required libraries:

```bash
py -m pip install -r requirements.txt
```

## Run the Application

```bash
py -m streamlit run app.py
```

Open the local URL displayed in the terminal.

## Model Disclaimer
This application is developed for educational purposes only. It is not intended for actual medical diagnosis or clinical decision-making.

## Author
Harshvardhan P

Panimalar Engineering College
Department of Artificial Intelligence and Machine Learning
