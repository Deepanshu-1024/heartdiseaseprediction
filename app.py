# app.py
from flask import Flask, request, render_template
import pickle
import pandas as pd
import numpy as np

app = Flask(__name__)

# Load the simplified model and scaler
try:
    model = pickle.load(open('simple_model.pkl', 'rb'))
    scaler = pickle.load(open('simple_scaler.pkl', 'rb'))
    model_columns = model.feature_names_in_
except FileNotFoundError:
    print("Model or scaler files not found. Please run train_simple_model.py first.")
    model, scaler, model_columns = None, None, []


@app.route('/')
def home():
    """Renders the main input page."""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Receives form data, preprocesses it, makes a prediction, and renders the result."""
    if model is None:
        return "Model not loaded. Please check server logs and run the training script."

    try:
        # Get data from the simplified form
        form_data = {
            'age': [int(request.form['age'])],
            'thalach': [int(request.form['thalach'])],
            'oldpeak': [float(request.form['oldpeak'])],
            'cp': [int(request.form['cp'])],
            'ca': [int(request.form['ca'])],
            'thal': [int(request.form['thal'])]
        }

        input_df = pd.DataFrame.from_dict(form_data)
        
        # Preprocess using the same steps as in training
        input_df_processed = pd.get_dummies(input_df, columns=['cp', 'ca', 'thal'], drop_first=True)
        input_df_processed = input_df_processed.reindex(columns=model_columns, fill_value=0)
        
        # Scale numerical features
        numerical_features = ['age', 'thalach', 'oldpeak']
        input_df_processed[numerical_features] = scaler.transform(input_df_processed[numerical_features])

        # Make prediction
        prediction = model.predict(input_df_processed)
        prediction_proba = model.predict_proba(input_df_processed)

        # Create result text
        if prediction[0] == 1:
            confidence = prediction_proba[0][1] * 100
            result_html = f'<p class="result-text high-risk">High Probability of Heart Disease</p><p>Model Confidence: {confidence:.2f}%</p>'
        else:
            confidence = prediction_proba[0][0] * 100
            result_html = f'<p class="result-text low-risk">Low Probability of Heart Disease</p><p>Model Confidence: {confidence:.2f}%</p>'

        return render_template('result.html', prediction_text=result_html)

    except Exception as e:
        return f"An error occurred: {e}"

if __name__ == "__main__":
    app.run(debug=True)