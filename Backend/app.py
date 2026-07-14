from flask import Flask, render_template, request, jsonify
import pandas as pd
from joblib import load
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# Load the trained model globally when the application starts
try:
    pipeline = load('stroke_prediction_model.joblib')
except Exception as e:
    pipeline = None
    print(f"Error loading model: {e}")

@app.route('/')
def home():
    try:
        return render_template('index.html')
    except Exception:
        return jsonify({"message": "API is running. Use POST /predict to get predictions."})

@app.route('/predict', methods=['POST'])
def predict():
    if not pipeline:
        return jsonify({'error': 'Model failed to load on server startup.'}), 500
        
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No input data provided. Ensure you are sending JSON data.'}), 400
            
        # Convert the incoming JSON dictionary to a pandas DataFrame
        # The model's pipeline expects a DataFrame format.
        df = pd.DataFrame([data])
        
        # Predict using the trained model
        prediction = pipeline.predict(df)
        
        # The prediction will be an array (e.g., [1] or [0]), so we extract the first element
        result = int(prediction[0])
        return jsonify({'stroke': result})
        
    except Exception as e:
        return jsonify({'error': f"Prediction error: {str(e)}"}), 500

if __name__ == '__main__':
    app.run(debug=True)
