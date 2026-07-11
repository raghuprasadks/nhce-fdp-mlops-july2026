"""
Client script to test the California Housing API
Demonstrates how to interact with the Flask API endpoints
"""

import requests
import json
from typing import Dict, List, Any

# API base URL
API_BASE_URL = "http://localhost:5000"

# Color codes for console output
class Colors:
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'


def print_section(title: str):
    """Print a formatted section header."""
    print(f"\n{Colors.HEADER}{Colors.BOLD}{'=' * 60}{Colors.ENDC}")
    print(f"{Colors.HEADER}{Colors.BOLD}{title:^60}{Colors.ENDC}")
    print(f"{Colors.HEADER}{Colors.BOLD}{'=' * 60}{Colors.ENDC}\n")


def print_success(message: str):
    """Print success message."""
    print(f"{Colors.OKGREEN}✓ {message}{Colors.ENDC}")


def print_error(message: str):
    """Print error message."""
    print(f"{Colors.FAIL}✗ {message}{Colors.ENDC}")


def print_info(message: str):
    """Print info message."""
    print(f"{Colors.OKCYAN}ℹ {message}{Colors.ENDC}")


def print_json(data: Dict) -> None:
    """Pretty print JSON data."""
    print(json.dumps(data, indent=2))


def test_home():
    """Test the home endpoint."""
    print_section("Testing Home Endpoint")
    
    try:
        response = requests.get(f"{API_BASE_URL}/")
        print_success(f"Status Code: {response.status_code}")
        print_json(response.json())
    except Exception as e:
        print_error(f"Failed: {str(e)}")


def test_health_check():
    """Test the health check endpoint."""
    print_section("Testing Health Check")
    
    try:
        response = requests.get(f"{API_BASE_URL}/api/health")
        print_success(f"Status Code: {response.status_code}")
        print_json(response.json())
    except Exception as e:
        print_error(f"Failed: {str(e)}")


def test_model_info():
    """Test the model info endpoint."""
    print_section("Testing Model Info Endpoint")
    
    try:
        response = requests.get(f"{API_BASE_URL}/api/model-info")
        print_success(f"Status Code: {response.status_code}")
        print_json(response.json())
    except Exception as e:
        print_error(f"Failed: {str(e)}")


def test_features():
    """Test the features endpoint."""
    print_section("Testing Features Endpoint")
    
    try:
        response = requests.get(f"{API_BASE_URL}/api/features")
        print_success(f"Status Code: {response.status_code}")
        data = response.json()
        print(f"\nRequired Features ({data['count']}):")
        for feature in data['features']:
            description = data['description'].get(feature, 'No description')
            print(f"  • {feature}: {description}")
    except Exception as e:
        print_error(f"Failed: {str(e)}")


def test_single_prediction():
    """Test single prediction endpoint."""
    print_section("Testing Single Prediction")
    
    # Example property data
    property_data = {
        "MedInc": 8.3252,
        "HouseAge": 41.0,
        "AveRooms": 6.984127,
        "AveBedrms": 1.023638,
        "Population": 322.0,
        "AveOccup": 2.555556,
        "Latitude": 37.88,
        "Longitude": -122.23
    }
    
    print_info("Sending property data:")
    print_json(property_data)
    
    try:
        response = requests.post(
            f"{API_BASE_URL}/api/predict",
            json=property_data,
            headers={"Content-Type": "application/json"}
        )
        print_success(f"Status Code: {response.status_code}")
        print_json(response.json())
    except Exception as e:
        print_error(f"Failed: {str(e)}")


def test_batch_prediction():
    """Test batch prediction endpoint."""
    print_section("Testing Batch Predictions")
    
    # Multiple properties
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
            },
            {
                "MedInc": 2.0,
                "HouseAge": 50.0,
                "AveRooms": 4.5,
                "AveBedrms": 1.0,
                "Population": 500.0,
                "AveOccup": 2.0,
                "Latitude": 36.5,
                "Longitude": -119.5
            }
        ]
    }
    
    print_info(f"Sending {len(batch_data['predictions'])} properties for prediction")
    
    try:
        response = requests.post(
            f"{API_BASE_URL}/api/predict-batch",
            json=batch_data,
            headers={"Content-Type": "application/json"}
        )
        print_success(f"Status Code: {response.status_code}")
        print_json(response.json())
    except Exception as e:
        print_error(f"Failed: {str(e)}")


def test_predict_examples():
    """Test the examples endpoint."""
    print_section("Testing Predict Examples")
    
    try:
        response = requests.get(f"{API_BASE_URL}/api/predict-example")
        print_success(f"Status Code: {response.status_code}")
        print_json(response.json())
    except Exception as e:
        print_error(f"Failed: {str(e)}")


def test_error_handling():
    """Test error handling with invalid requests."""
    print_section("Testing Error Handling")
    
    # Test 1: Invalid endpoint
    print("\n1. Testing 404 - Invalid Endpoint")
    try:
        response = requests.get(f"{API_BASE_URL}/api/invalid")
        print_info(f"Status Code: {response.status_code}")
        print_json(response.json())
    except Exception as e:
        print_error(f"Failed: {str(e)}")
    
    # Test 2: Missing required fields
    print("\n2. Testing Missing Required Fields")
    incomplete_data = {
        "MedInc": 8.0,
        "HouseAge": 41.0
        # Missing other required fields
    }
    try:
        response = requests.post(
            f"{API_BASE_URL}/api/predict",
            json=incomplete_data,
            headers={"Content-Type": "application/json"}
        )
        print_info(f"Status Code: {response.status_code}")
        print_json(response.json())
    except Exception as e:
        print_error(f"Failed: {str(e)}")
    
    # Test 3: Invalid data type
    print("\n3. Testing Invalid Data Type")
    invalid_data = {
        "MedInc": "not_a_number",
        "HouseAge": 41.0,
        "AveRooms": 6.984127,
        "AveBedrms": 1.023638,
        "Population": 322.0,
        "AveOccup": 2.555556,
        "Latitude": 37.88,
        "Longitude": -122.23
    }
    try:
        response = requests.post(
            f"{API_BASE_URL}/api/predict",
            json=invalid_data,
            headers={"Content-Type": "application/json"}
        )
        print_info(f"Status Code: {response.status_code}")
        print_json(response.json())
    except Exception as e:
        print_error(f"Failed: {str(e)}")


def interactive_prediction():
    """Interactive mode for making custom predictions."""
    print_section("Interactive Prediction Mode")
    
    feature_names = [
        "MedInc",
        "HouseAge",
        "AveRooms",
        "AveBedrms",
        "Population",
        "AveOccup",
        "Latitude",
        "Longitude"
    ]
    
    feature_descriptions = {
        "MedInc": "Median income in block (scaled)",
        "HouseAge": "Median house age in block",
        "AveRooms": "Average number of rooms per household",
        "AveBedrms": "Average number of bedrooms per household",
        "Population": "Block population",
        "AveOccup": "Average household occupation",
        "Latitude": "Latitude",
        "Longitude": "Longitude"
    }
    
    print("\nEnter property details (press Enter to skip and use defaults):\n")
    
    prediction_data = {}
    defaults = {
        "MedInc": 8.3,
        "HouseAge": 41.0,
        "AveRooms": 7.0,
        "AveBedrms": 1.0,
        "Population": 322.0,
        "AveOccup": 2.6,
        "Latitude": 37.88,
        "Longitude": -122.23
    }
    
    for feature in feature_names:
        description = feature_descriptions.get(feature, "")
        default_value = defaults[feature]
        
        while True:
            try:
                user_input = input(
                    f"{Colors.OKCYAN}{feature}{Colors.ENDC} ({description}) "
                    f"[default: {default_value}]: "
                )
                
                if user_input.strip() == "":
                    prediction_data[feature] = default_value
                else:
                    prediction_data[feature] = float(user_input)
                break
            except ValueError:
                print_error("Please enter a valid number")
    
    print_info("Sending prediction request...")
    
    try:
        response = requests.post(
            f"{API_BASE_URL}/api/predict",
            json=prediction_data,
            headers={"Content-Type": "application/json"}
        )
        print_success(f"Status Code: {response.status_code}")
        result = response.json()
        
        if 'prediction' in result:
            print(f"\n{Colors.BOLD}Prediction Result:{Colors.ENDC}")
            print(f"  Estimated Price: {result['prediction']['formatted_price']}")
            print(f"  Price (in $100k): {result['prediction']['price_in_100k']:.4f}")
        else:
            print_json(result)
    except Exception as e:
        print_error(f"Failed: {str(e)}")


def main():
    """Main function to run all tests."""
    print(f"\n{Colors.HEADER}{Colors.BOLD}")
    print("=" * 60)
    print("CALIFORNIA HOUSING API - CLIENT TEST SUITE".center(60))
    print("=" * 60)
    print(f"{Colors.ENDC}\n")
    
    print_info(f"API Base URL: {API_BASE_URL}\n")
    
    # Check if API is running
    try:
        response = requests.get(f"{API_BASE_URL}/api/health", timeout=2)
        print_success("API is running and responding\n")
    except requests.exceptions.ConnectionError:
        print_error("Cannot connect to API")
        print_info("Make sure the API is running: python api_california_housing.py")
        return
    
    # Run tests
    test_home()
    test_health_check()
    test_model_info()
    test_features()
    test_single_prediction()
    test_batch_prediction()
    test_predict_examples()
    test_error_handling()
    
    # Interactive mode
    print_section("Additional Options")
    print("\nOptions:")
    print("  1. Run interactive prediction")
    print("  2. Exit")
    
    choice = input("\nEnter your choice (1 or 2): ").strip()
    
    if choice == "1":
        interactive_prediction()
    
    print(f"\n{Colors.OKGREEN}Test suite completed!{Colors.ENDC}\n")


if __name__ == "__main__":
    main()
