from flask import Flask, render_template, request, jsonify
import numpy as np
import joblib
import os

app = Flask(__name__)

# Load the trained model
MODEL_PATH = 'model/breast_cancer_model.pkl'

try:
    model_data = joblib.load(MODEL_PATH)
    model = model_data['model']
    scaler = model_data['scaler']
    feature_names = model_data['feature_names']
    print("Model loaded successfully!")
    print(f"Features: {feature_names}")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None
    scaler = None
    feature_names = None

@app.route('/')
def home():
    """Render the home page"""
    if model is None:
        return "ERROR: Model not found. Please run model_development.py first!", 500
    
    return render_template('index.html', features=feature_names)

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests"""
    try:
        if model is None:
            return jsonify({
                'error': 'Model not loaded. Please run model_development.py first.'
            }), 500
        
        # Get input values from form
        features = []
        for feature in feature_names:
            value = request.form.get(feature)
            if value is None or value == '':
                return jsonify({
                    'error': f'Missing value for {feature}'
                }), 400
            features.append(float(value))
        
        # Convert to numpy array and reshape
        input_array = np.array(features).reshape(1, -1)
        
        # Scale the input
        input_scaled = scaler.transform(input_array)
        
        # Make prediction
        prediction = model.predict(input_scaled)[0]
        prediction_proba = model.predict_proba(input_scaled)[0]
        
        # Prepare result
        result = {
            'prediction': 'Benign (Not Cancer)' if prediction == 1 else 'Malignant (Cancer)',
            'prediction_class': int(prediction),
            'confidence': {
                'malignant': round(float(prediction_proba[0]) * 100, 2),
                'benign': round(float(prediction_proba[1]) * 100, 2)
            },
            'input_values': {name: val for name, val in zip(feature_names, features)}
        }
        
        return jsonify(result)
    
    except ValueError as e:
        return jsonify({
            'error': f'Invalid input: {str(e)}'
        }), 400
    except Exception as e:
        return jsonify({
            'error': f'Prediction error: {str(e)}'
        }), 500

@app.route('/health')
def health():
    """Health check endpoint for deployment"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None
    })

if __name__ == '__main__':
    # Get port from environment variable or use 5000 as default
    port = int(os.environ.get('PORT', 5002))
    
    # Run the app
    app.run(host='0.0.0.0', port=port, debug=True)
