#!/usr/bin/env python3
"""
Test script for the Titanic Survival Prediction API
Run this script to test the FastAPI endpoints
"""

import requests
import json
import time

# API base URL
BASE_URL = "http://localhost:8000"

# Test data samples
test_passengers = [
    {
        "name": "First class female passenger",
        "data": {
            "pclass": 1,
            "age": 29.0,
            "sibsp": 0,
            "parch": 0,
            "fare": 75.0,
            "family_size": 1,
            "sex_encoded": 0,  # female
            "embarked_encoded": 2,  # Southampton
            "adult_male_encoded": 0  # not adult male
        }
    },
    {
        "name": "Third class male passenger with family",
        "data": {
            "pclass": 3,
            "age": 25.0,
            "sibsp": 1,
            "parch": 2,
            "fare": 15.0,
            "family_size": 4,
            "sex_encoded": 1,  # male
            "embarked_encoded": 2,  # Southampton
            "adult_male_encoded": 1  # adult male
        }
    },
    {
        "name": "Second class elderly woman",
        "data": {
            "pclass": 2,
            "age": 65.0,
            "sibsp": 1,
            "parch": 0,
            "fare": 25.0,
            "family_size": 2,
            "sex_encoded": 0,  # female
            "embarked_encoded": 1,  # Queenstown
            "adult_male_encoded": 0  # not adult male
        }
    }
]

def test_health_endpoint():
    """Test the health check endpoint"""
    try:
        response = requests.get(f"{BASE_URL}/health")
        if response.status_code == 200:
            print("✅ Health check passed")
            print(f"   Response: {response.json()}")
            return True
        else:
            print(f"❌ Health check failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Health check error: {e}")
        return False

def test_prediction_endpoint():
    """Test individual prediction endpoint"""
    print("\n🧪 Testing prediction endpoint...")
    
    for i, passenger in enumerate(test_passengers, 1):
        try:
            response = requests.post(f"{BASE_URL}/predict", json=passenger["data"])
            
            if response.status_code == 200:
                result = response.json()
                print(f"✅ Test {i}: {passenger['name']}")
                print(f"   Survived: {result['survived']}")
                print(f"   Probability: {result['survival_probability']:.2%}")
                print(f"   Confidence: {result['confidence']}")
            else:
                print(f"❌ Test {i} failed: {response.status_code}")
                print(f"   Error: {response.text}")
                
        except Exception as e:
            print(f"❌ Test {i} error: {e}")
        
        print("-" * 50)

def test_batch_endpoint():
    """Test batch prediction endpoint"""
    print("\n📦 Testing batch prediction endpoint...")
    
    try:
        batch_data = [passenger["data"] for passenger in test_passengers]
        response = requests.post(f"{BASE_URL}/predict_batch", json=batch_data)
        
        if response.status_code == 200:
            results = response.json()
            print(f"✅ Batch prediction successful - {len(results)} results")
            for i, (passenger, result) in enumerate(zip(test_passengers, results)):
                print(f"   {i+1}. {passenger['name']}: {result['message']} ({result['survival_probability']:.2%})")
        else:
            print(f"❌ Batch prediction failed: {response.status_code}")
            
    except Exception as e:
        print(f"❌ Batch prediction error: {e}")

def test_model_info_endpoint():
    """Test model info endpoint"""
    print("\n📊 Testing model info endpoint...")
    
    try:
        response = requests.get(f"{BASE_URL}/model_info")
        
        if response.status_code == 200:
            info = response.json()
            print("✅ Model info retrieved successfully")
            print(f"   Model type: {info['model_type']}")
            print(f"   Number of features: {info['n_features']}")
            print(f"   Features: {', '.join(info['features'][:5])}...")
        else:
            print(f"❌ Model info failed: {response.status_code}")
            
    except Exception as e:
        print(f"❌ Model info error: {e}")

def main():
    """Run all API tests"""
    print("🚀 Starting API Test Suite")
    print("=" * 60)
    
    # Test health endpoint first
    if not test_health_endpoint():
        print("\n❌ API not accessible. Make sure the server is running:")
        print("   python app.py")
        return
    
    # Run all tests
    test_prediction_endpoint()
    test_batch_endpoint()
    test_model_info_endpoint()
    
    print("\n🎉 Test suite completed!")
    print("\n📚 To view API documentation, visit: http://localhost:8000/docs")

if __name__ == "__main__":
    main()
