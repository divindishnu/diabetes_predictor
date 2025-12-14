from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns
import pandas as pd
import os
import uuid

app = Flask(__name__, static_folder='static')

# Load the trained model
model = joblib.load('diabetes_model.pkl')

@app.route('/')
def home():
    # Renders the HTML file
    return render_template('index.html')

# Route for plots page
@app.route('/plots')
def plots():
    return render_template('plots.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Get the JSON data from the form
    data = request.get_json(force=True)

    # Remove 'Name' if present
    features_data = {k: v for k, v in data.items() if k not in ['Name', 'Pregnancies', 'SkinThickness']}
    features = np.array(list(features_data.values())).reshape(1, -1)

    # Make prediction
    prediction = model.predict(features)
    probability = None
    if hasattr(model, 'predict_proba'):
        probability = float(model.predict_proba(features)[0][1])

    # Return result as JSON
    return jsonify({
        'prediction': int(prediction[0]),
        'probability': probability
    })

# New route to generate patient-specific plots
@app.route('/generate_plots', methods=['POST'])
def generate_plots():
    data = request.get_json(force=True)
    name = data.pop('Name', None)
    # Remove Pregnancies and SkinThickness if present
    data.pop('Pregnancies', None)
    data.pop('SkinThickness', None)
    # Convert to DataFrame for plotting
    patient_df = pd.DataFrame([data])

    # Generate unique filenames
    plot_id = str(uuid.uuid4())
    hist_path = f'static/plot/patient_hist_{plot_id}.png'
    corr_path = f'static/plot/patient_corr_{plot_id}.png'

    # Histogram for patient features
    plt.figure(figsize=(8, 4))
    patient_df.T.plot(kind='bar', legend=False)
    title = f"{name}'s Feature Histogram" if name else 'Patient Feature Histogram'
    plt.title(title)
    plt.ylabel('Value')
    plt.tight_layout()
    plt.savefig(hist_path)
    plt.close()

    # Correlation heatmap using the full dataset
    df = pd.read_csv('diabetes.csv')
    df = df.drop(['Pregnancies', 'SkinThickness', 'Outcome'], axis=1)
    plt.figure(figsize=(6, 4))
    sns.heatmap(df.corr(), annot=True, cmap='viridis', fmt='.2f')
    title = f"Feature Correlation (Full Dataset)"
    plt.title(title)
    plt.tight_layout()
    plt.savefig(corr_path)
    plt.close()

    return jsonify({
        'histogram_url': '/' + hist_path.replace('\\', '/'),
        'correlation_url': '/' + corr_path.replace('\\', '/')
    })

# ✅ This part will actually run the server
if __name__ == '__main__':
    app.run(debug=True)

