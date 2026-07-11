"""
Flask API for California Housing Linear Regression Model
Provides REST endpoints to make predictions using the trained model
"""

from flask import Flask, request, jsonify
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
import logging
from datetime import datetime

# Initialize Flask app
app = Flask(__name__)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global variables to store model and scaler
model = None
scaler = None
feature_names = None
model_info = {}


def initialize_model():
    """Initialize and train the model on startup."""
    global model, scaler, feature_names, model_info
    
    logger.info("Initializing model...")
    
    try:
        # Load dataset
        housing = fetch_california_housing()
        X = housing.data
        y = housing.target
        feature_names = housing.feature_names
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train model
        model = LinearRegression()
        model.fit(X_train_scaled, y_train)
        
        # Calculate metrics
        train_r2 = model.score(X_train_scaled, y_train)
        test_r2 = model.score(X_test_scaled, y_test)
        
        # Store model info
        model_info = {
            'status': 'initialized',
            'timestamp': datetime.now().isoformat(),
            'training_samples': len(X_train),
            'test_samples': len(X_test),
            'features': len(feature_names),
            'feature_names': list(feature_names),
            'train_r2_score': float(train_r2),
            'test_r2_score': float(test_r2),
            'model_coefficients': {str(name): float(coef) for name, coef in zip(feature_names, model.coef_)},
            'intercept': float(model.intercept_)
        }
        
        logger.info("✓ Model initialized successfully")
        
    except Exception as e:
        logger.error(f"Error initializing model: {str(e)}")
        raise


# Initialize model on app startup
with app.app_context():
    initialize_model()


# ==================== Routes ====================

@app.route('/', methods=['GET'])
def home():
    """Welcome endpoint."""
    return jsonify({
        'message': 'Welcome to California Housing Price Prediction API',
        'version': '1.0',
        'description': 'Linear Regression model for predicting California house prices',
        'endpoints': {
            'GET /': 'This welcome message',
            'GET /api/model-info': 'Get model information and statistics',
            'GET /api/features': 'Get list of required features',
            'POST /api/predict': 'Make a single prediction',
            'POST /api/predict-batch': 'Make multiple predictions',
            'GET /api/health': 'Health check'
        }
    }), 200


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'timestamp': datetime.now().isoformat()
    }), 200


@app.route('/api/model-info', methods=['GET'])
def get_model_info():
    """Get detailed model information."""
    return jsonify(model_info), 200


@app.route('/api/features', methods=['GET'])
def get_features():
    """Get list of required features for prediction."""
    return jsonify({
        'features': list(feature_names),
        'count': len(feature_names),
        'description': {
            'MedInc': 'Median income in block (scaled)',
            'HouseAge': 'Median house age in block',
            'AveRooms': 'Average number of rooms per household',
            'AveBedrms': 'Average number of bedrooms per household',
            'Population': 'Block population',
            'AveOccup': 'Average household occupation',
            'Latitude': 'Latitude',
            'Longitude': 'Longitude'
        }
    }), 200


@app.route('/api/predict', methods=['POST'])
def predict_single():
    """
    Make a single prediction.
    Expected JSON format:
    {
        "MedInc": value,
        "HouseAge": value,
        "AveRooms": value,
        "AveBedrms": value,
        "Population": value,
        "AveOccup": value,
        "Latitude": value,
        "Longitude": value
    }
    """
    try:
        data = request.get_json()
        
        if data is None:
            return jsonify({
                'error': 'No JSON data provided',
                'required_fields': list(feature_names)
            }), 400
        
        # Validate required fields
        missing_fields = [f for f in feature_names if f not in data]
        if missing_fields:
            return jsonify({
                'error': f'Missing required fields: {missing_fields}',
                'required_fields': list(feature_names)
            }), 400
        
        # Create feature array in correct order
        features_array = np.array([[data[feature] for feature in feature_names]])
        
        # Scale features
        features_scaled = scaler.transform(features_array)
        
        # Make prediction
        prediction = model.predict(features_scaled)[0]
        
        # Convert to price (multiply by 100,000)
        estimated_price = prediction * 100000
        
        return jsonify({
            'success': True,
            'input': data,
            'prediction': {
                'price_in_100k': float(prediction),
                'estimated_price_usd': float(estimated_price),
                'formatted_price': f"${estimated_price:,.2f}"
            },
            'timestamp': datetime.now().isoformat()
        }), 200
        
    except ValueError as ve:
        return jsonify({
            'error': f'Invalid input values: {str(ve)}',
            'required_fields': list(feature_names)
        }), 400
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500


@app.route('/api/predict-batch', methods=['POST'])
def predict_batch():
    """
    Make multiple predictions.
    Expected JSON format:
    {
        "predictions": [
            {feature1: value, feature2: value, ...},
            {feature1: value, feature2: value, ...},
            ...
        ]
    }
    """
    try:
        data = request.get_json()
        
        if data is None or 'predictions' not in data:
            return jsonify({
                'error': 'JSON with "predictions" array is required'
            }), 400
        
        predictions_list = data['predictions']
        
        if not isinstance(predictions_list, list):
            return jsonify({
                'error': '"predictions" must be a list'
            }), 400
        
        if len(predictions_list) == 0:
            return jsonify({
                'error': 'predictions list cannot be empty'
            }), 400
        
        results = []
        errors = []
        
        for idx, pred_data in enumerate(predictions_list):
            try:
                # Validate required fields
                missing_fields = [f for f in feature_names if f not in pred_data]
                if missing_fields:
                    errors.append({
                        'index': idx,
                        'error': f'Missing fields: {missing_fields}'
                    })
                    continue
                
                # Create feature array
                features_array = np.array([[pred_data[feature] for feature in feature_names]])
                
                # Scale and predict
                features_scaled = scaler.transform(features_array)
                prediction = model.predict(features_scaled)[0]
                estimated_price = prediction * 100000
                
                results.append({
                    'index': idx,
                    'input': pred_data,
                    'prediction': {
                        'price_in_100k': float(prediction),
                        'estimated_price_usd': float(estimated_price),
                        'formatted_price': f"${estimated_price:,.2f}"
                    }
                })
                
            except Exception as e:
                errors.append({
                    'index': idx,
                    'error': str(e)
                })
        
        response = {
            'total_requested': len(predictions_list),
            'successful': len(results),
            'failed': len(errors),
            'results': results
        }
        
        if errors:
            response['errors'] = errors
        
        response['timestamp'] = datetime.now().isoformat()
        
        status_code = 200 if len(errors) == 0 else 207  # 207 Multi-Status
        return jsonify(response), status_code
        
    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        return jsonify({'error': f'Batch prediction failed: {str(e)}'}), 500


@app.route('/api/predict-example', methods=['GET'])
def predict_example():
    """Get example predictions for testing."""
    try:
        # Example 1: Average property
        example1 = {
            'MedInc': 8.3252,
            'HouseAge': 41.0,
            'AveRooms': 6.984127,
            'AveBedrms': 1.023638,
            'Population': 322.0,
            'AveOccup': 2.555556,
            'Latitude': 37.88,
            'Longitude': -122.23
        }
        
        # Example 2: Premium property
        example2 = {
            'MedInc': 15.0,
            'HouseAge': 25.0,
            'AveRooms': 8.0,
            'AveBedrms': 3.0,
            'Population': 1000.0,
            'AveOccup': 3.5,
            'Latitude': 37.8,
            'Longitude': -122.2
        }
        
        # Example 3: Budget property
        example3 = {
            'MedInc': 2.0,
            'HouseAge': 50.0,
            'AveRooms': 4.5,
            'AveBedrms': 1.0,
            'Population': 500.0,
            'AveOccup': 2.0,
            'Latitude': 36.5,
            'Longitude': -119.5
        }
        
        examples = [example1, example2, example3]
        batch_request = {'predictions': examples}
        
        # Make predictions using the existing function
        results = []
        for idx, pred_data in enumerate(examples):
            features_array = np.array([[pred_data[feature] for feature in feature_names]])
            features_scaled = scaler.transform(features_array)
            prediction = model.predict(features_scaled)[0]
            estimated_price = prediction * 100000
            
            results.append({
                'example': f'Example {idx + 1}',
                'category': ['Average', 'Premium', 'Budget'][idx],
                'input': pred_data,
                'prediction': {
                    'price_in_100k': float(prediction),
                    'estimated_price_usd': float(estimated_price),
                    'formatted_price': f"${estimated_price:,.2f}"
                }
            })
        
        return jsonify({
            'description': 'Example predictions for different property types',
            'examples': results,
            'usage': 'Use these as reference for making API calls to /api/predict or /api/predict-batch'
        }), 200
        
    except Exception as e:
        logger.error(f"Example prediction error: {str(e)}")
        return jsonify({'error': f'Error generating examples: {str(e)}'}), 500


# ==================== Error Handlers ====================

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors."""
    return jsonify({
        'error': 'Endpoint not found',
        'message': 'Please check the API documentation at GET /'
    }), 404


@app.errorhandler(405)
def method_not_allowed(error):
    """Handle 405 errors."""
    return jsonify({
        'error': 'Method not allowed',
        'message': 'Please check the API documentation at GET /'
    }), 405


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors."""
    logger.error(f"Internal server error: {str(error)}")
    return jsonify({
        'error': 'Internal server error',
        'message': 'An unexpected error occurred'
    }), 500


# ==================== Main ====================

if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("CALIFORNIA HOUSING PRICE PREDICTION API")
    print("=" * 60)
    print("\n✓ Model initialized and ready!")
    print("\nAPI Endpoints:")
    print("  GET  /                    - Welcome & API documentation")
    print("  GET  /api/health          - Health check")
    print("  GET  /api/model-info      - Model information & metrics")
    print("  GET  /api/features        - Required features list")
    print("  POST /api/predict         - Single prediction")
    print("  POST /api/predict-batch   - Multiple predictions")
    print("  GET  /api/predict-example - Example predictions")
    print("\n" + "=" * 60)
    print("Starting Flask server on http://localhost:5000")
    print("=" * 60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
