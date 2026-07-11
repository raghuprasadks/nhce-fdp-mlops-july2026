# California Housing Price Prediction API

## Overview

A Flask-based REST API that provides machine learning predictions for California house prices using a Linear Regression model trained on the publicly available California Housing dataset.

**Base URL:** `http://localhost:5000`

---

## Quick Start

### 1. Start the API Server

```powershell
cd d:\kaushalya\consultancy\nhce\2026\nhce\aiml\mlops\mlopsfullstack
.\myenv\Scripts\activate
python api_california_housing.py
```

The API will start on `http://localhost:5000` and display:
```
Starting Flask server on http://localhost:5000
```

### 2. Test the API

In a new terminal:

```powershell
cd d:\kaushalya\consultancy\nhce\2026\nhce\aiml\mlops\mlopsfullstack
.\myenv\Scripts\activate
python test_api_client.py
```

---

## API Endpoints

### 1. **GET /** - Welcome & Documentation

Returns API overview and available endpoints.

**Request:**
```bash
curl -X GET http://localhost:5000/
```

**Response (200):**
```json
{
  "message": "Welcome to California Housing Price Prediction API",
  "version": "1.0",
  "description": "Linear Regression model for predicting California house prices",
  "endpoints": {
    "GET /": "This welcome message",
    "GET /api/model-info": "Get model information and statistics",
    "GET /api/features": "Get list of required features",
    "POST /api/predict": "Make a single prediction",
    "POST /api/predict-batch": "Make multiple predictions",
    "GET /api/health": "Health check"
  }
}
```

---

### 2. **GET /api/health** - Health Check

Check if the API and model are running properly.

**Request:**
```bash
curl -X GET http://localhost:5000/api/health
```

**Response (200):**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "timestamp": "2026-07-11T12:34:56.789012"
}
```

---

### 3. **GET /api/model-info** - Model Information

Get detailed information about the trained model, including metrics and coefficients.

**Request:**
```bash
curl -X GET http://localhost:5000/api/model-info
```

**Response (200):**
```json
{
  "status": "initialized",
  "timestamp": "2026-07-11T10:20:30.123456",
  "training_samples": 16512,
  "test_samples": 4128,
  "features": 8,
  "feature_names": [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude"
  ],
  "train_r2_score": 0.5757,
  "test_r2_score": 0.5719,
  "model_coefficients": {
    "MedInc": 0.4519,
    "HouseAge": 0.0094,
    "AveRooms": -0.0391,
    "AveBedrms": -0.0437,
    "Population": -0.0000,
    "AveOccup": -0.0044,
    "Latitude": 0.4347,
    "Longitude": -0.4345
  },
  "intercept": -36.7119
}
```

---

### 4. **GET /api/features** - Required Features

Get the list of required features and their descriptions for making predictions.

**Request:**
```bash
curl -X GET http://localhost:5000/api/features
```

**Response (200):**
```json
{
  "features": [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude"
  ],
  "count": 8,
  "description": {
    "MedInc": "Median income in block (scaled)",
    "HouseAge": "Median house age in block",
    "AveRooms": "Average number of rooms per household",
    "AveBedrms": "Average number of bedrooms per household",
    "Population": "Block population",
    "AveOccup": "Average household occupation",
    "Latitude": "Latitude",
    "Longitude": "Longitude"
  }
}
```

---

### 5. **POST /api/predict** - Single Prediction

Make a single house price prediction.

**Request:**
```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "MedInc": 8.3252,
    "HouseAge": 41.0,
    "AveRooms": 6.984127,
    "AveBedrms": 1.023638,
    "Population": 322.0,
    "AveOccup": 2.555556,
    "Latitude": 37.88,
    "Longitude": -122.23
  }'
```

**Python Example:**
```python
import requests

data = {
    "MedInc": 8.3252,
    "HouseAge": 41.0,
    "AveRooms": 6.984127,
    "AveBedrms": 1.023638,
    "Population": 322.0,
    "AveOccup": 2.555556,
    "Latitude": 37.88,
    "Longitude": -122.23
}

response = requests.post(
    "http://localhost:5000/api/predict",
    json=data
)

print(response.json())
```

**Response (200):**
```json
{
  "success": true,
  "input": {
    "MedInc": 8.3252,
    "HouseAge": 41.0,
    "AveRooms": 6.984127,
    "AveBedrms": 1.023638,
    "Population": 322.0,
    "AveOccup": 2.555556,
    "Latitude": 37.88,
    "Longitude": -122.23
  },
  "prediction": {
    "price_in_100k": 4.5234,
    "estimated_price_usd": 452340.00,
    "formatted_price": "$452,340.00"
  },
  "timestamp": "2026-07-11T12:45:30.123456"
}
```

**Error Response (400 - Missing Fields):**
```json
{
  "error": "Missing required fields: ['AveRooms', 'Population']",
  "required_fields": ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "Latitude", "Longitude"]
}
```

---

### 6. **POST /api/predict-batch** - Multiple Predictions

Make multiple predictions in a single request.

**Request:**
```bash
curl -X POST http://localhost:5000/api/predict-batch \
  -H "Content-Type: application/json" \
  -d '{
    "predictions": [
      {
        "MedInc": 8.3252,
        "HouseAge": 41.0,
        "AveRooms": 6.984127,
        "AveBedrms": 1.023638,
        "Population": 322.0,
        "AveOccup": 2.555556,
        "Latitude": 37.88,
        "Longitude": -122.23
      },
      {
        "MedInc": 15.0,
        "HouseAge": 25.0,
        "AveRooms": 8.0,
        "AveBedrms": 3.0,
        "Population": 1000.0,
        "AveOccup": 3.5,
        "Latitude": 37.8,
        "Longitude": -122.2
      }
    ]
  }'
```

**Python Example:**
```python
import requests

batch_data = {
    "predictions": [
        {
            "MedInc": 8.3252,
            "HouseAge": 41.0,
            "AveRooms": 6.984127,
            "AveBedrms": 1.023638,
            "Population": 322.0,
            "AveOccup": 2.555556,
            "Latitude": 37.88,
            "Longitude": -122.23
        },
        {
            "MedInc": 15.0,
            "HouseAge": 25.0,
            "AveRooms": 8.0,
            "AveBedrms": 3.0,
            "Population": 1000.0,
            "AveOccup": 3.5,
            "Latitude": 37.8,
            "Longitude": -122.2
        }
    ]
}

response = requests.post(
    "http://localhost:5000/api/predict-batch",
    json=batch_data
)

print(response.json())
```

**Response (200):**
```json
{
  "total_requested": 2,
  "successful": 2,
  "failed": 0,
  "results": [
    {
      "index": 0,
      "input": {
        "MedInc": 8.3252,
        "HouseAge": 41.0,
        "AveRooms": 6.984127,
        "AveBedrms": 1.023638,
        "Population": 322.0,
        "AveOccup": 2.555556,
        "Latitude": 37.88,
        "Longitude": -122.23
      },
      "prediction": {
        "price_in_100k": 4.5234,
        "estimated_price_usd": 452340.00,
        "formatted_price": "$452,340.00"
      }
    },
    {
      "index": 1,
      "input": {
        "MedInc": 15.0,
        "HouseAge": 25.0,
        "AveRooms": 8.0,
        "AveBedrms": 3.0,
        "Population": 1000.0,
        "AveOccup": 3.5,
        "Latitude": 37.8,
        "Longitude": -122.2
      },
      "prediction": {
        "price_in_100k": 5.2134,
        "estimated_price_usd": 521340.00,
        "formatted_price": "$521,340.00"
      }
    }
  ],
  "timestamp": "2026-07-11T12:46:30.123456"
}
```

**Response (207 - Partial Success):**
```json
{
  "total_requested": 3,
  "successful": 2,
  "failed": 1,
  "results": [...],
  "errors": [
    {
      "index": 2,
      "error": "Missing fields: ['Latitude', 'Longitude']"
    }
  ],
  "timestamp": "2026-07-11T12:47:00.123456"
}
```

---

### 7. **GET /api/predict-example** - Example Predictions

Get pre-computed example predictions for different property types.

**Request:**
```bash
curl -X GET http://localhost:5000/api/predict-example
```

**Response (200):**
```json
{
  "description": "Example predictions for different property types",
  "examples": [
    {
      "example": "Example 1",
      "category": "Average",
      "input": {
        "MedInc": 8.3252,
        "HouseAge": 41.0,
        "AveRooms": 6.984127,
        "AveBedrms": 1.023638,
        "Population": 322.0,
        "AveOccup": 2.555556,
        "Latitude": 37.88,
        "Longitude": -122.23
      },
      "prediction": {
        "price_in_100k": 4.5234,
        "estimated_price_usd": 452340.00,
        "formatted_price": "$452,340.00"
      }
    },
    {
      "example": "Example 2",
      "category": "Premium",
      "input": {...},
      "prediction": {...}
    },
    {
      "example": "Example 3",
      "category": "Budget",
      "input": {...},
      "prediction": {...}
    }
  ],
  "usage": "Use these as reference for making API calls to /api/predict or /api/predict-batch"
}
```

---

## Feature Reference

| Feature | Description | Type | Range |
|---------|-------------|------|-------|
| **MedInc** | Median income in block (scaled) | Float | 0.5 - 15.0 |
| **HouseAge** | Median house age in block (years) | Float | 1.0 - 52.0 |
| **AveRooms** | Average number of rooms per household | Float | 1.0 - 141.0 |
| **AveBedrms** | Average number of bedrooms per household | Float | 0.3 - 34.0 |
| **Population** | Block population | Float | 3 - 35,682 |
| **AveOccup** | Average household occupation | Float | 0.7 - 55.0 |
| **Latitude** | Block latitude | Float | 32.54 - 41.95 |
| **Longitude** | Block longitude | Float | -124.35 - -114.31 |

---

## HTTP Status Codes

| Status | Meaning |
|--------|---------|
| **200** | Success - Request processed successfully |
| **207** | Multi-Status - Partial success in batch operations |
| **400** | Bad Request - Invalid input or missing required fields |
| **404** | Not Found - Endpoint does not exist |
| **405** | Method Not Allowed - Wrong HTTP method used |
| **500** | Internal Server Error - Server-side error |

---

## Error Handling

### Example Error Response

**Missing Required Fields:**
```json
{
  "error": "Missing required fields: ['Population', 'Latitude']",
  "required_fields": ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "Latitude", "Longitude"]
}
```

**Invalid Data Type:**
```json
{
  "error": "Invalid input values: could not convert string to float: 'invalid'",
  "required_fields": ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "Latitude", "Longitude"]
}
```

**Invalid Endpoint:**
```json
{
  "error": "Endpoint not found",
  "message": "Please check the API documentation at GET /"
}
```

---

## Usage Examples

### Example 1: Using Python Requests

```python
import requests

# Single prediction
url = "http://localhost:5000/api/predict"

property_data = {
    "MedInc": 8.0,
    "HouseAge": 30.0,
    "AveRooms": 5.0,
    "AveBedrms": 1.0,
    "Population": 500.0,
    "AveOccup": 2.5,
    "Latitude": 37.5,
    "Longitude": -122.0
}

response = requests.post(url, json=property_data)

if response.status_code == 200:
    result = response.json()
    print(f"Predicted Price: {result['prediction']['formatted_price']}")
else:
    print(f"Error: {response.json()}")
```

### Example 2: Using cURL

```bash
# Get model info
curl -X GET http://localhost:5000/api/model-info

# Make a prediction
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d @property.json
```

### Example 3: Using Node.js

```javascript
const axios = require('axios');

const propertyData = {
  MedInc: 8.3252,
  HouseAge: 41.0,
  AveRooms: 6.984127,
  AveBedrms: 1.023638,
  Population: 322.0,
  AveOccup: 2.555556,
  Latitude: 37.88,
  Longitude: -122.23
};

axios.post('http://localhost:5000/api/predict', propertyData)
  .then(response => {
    console.log('Prediction:', response.data.prediction.formatted_price);
  })
  .catch(error => {
    console.error('Error:', error.response.data);
  });
```

---

## Model Information

**Model Type:** Linear Regression

**Dataset:** California Housing Dataset (from scikit-learn)

**Training Samples:** 16,512

**Test Samples:** 4,128

**Number of Features:** 8

**R² Score (Training):** ~0.576

**R² Score (Testing):** ~0.572

**RMSE (Test):** ~0.73 (in $100k)

---

## Troubleshooting

### API Not Responding

```bash
# Check if API is running
curl -X GET http://localhost:5000/api/health

# If connection refused, start the API:
python api_california_housing.py
```

### Invalid JSON Response

Ensure Content-Type header is set:
```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"MedInc": 8.0, ...}'
```

### Missing Fields Error

Verify all 8 required fields are included in the request:
```bash
curl -X GET http://localhost:5000/api/features
```

---

## Performance Notes

- **Single Prediction:** ~5-10ms per request
- **Batch Prediction:** ~2-3ms per prediction (efficient for multiple predictions)
- **Model Loading:** ~1-2 seconds on startup

---

## License

This API uses the California Housing Dataset which is publicly available from scikit-learn.

---

## Support

For issues or feature requests, refer to the main model documentation in `california_housing_model.py`.
