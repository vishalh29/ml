# FastAPI Deployment Simulation for Titanic Survival Prediction
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pickle
import pandas as pd
import numpy as np
from typing import Dict

# Initialize FastAPI app
app = FastAPI(title="Titanic Survival Prediction API", version="1.0.0")

# Load trained model and features
try:
    with open('titanic_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('features.pkl', 'rb') as f:
        features = pickle.load(f)
    print(f"Model loaded successfully. Features: {features}")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None
    features = None

# Define input schema
class PassengerData(BaseModel):
    """
    Input schema for passenger data
    All features required for prediction
    """
    pclass: int  # Passenger class (1, 2, or 3)
    age: float   # Age in years
    sibsp: int   # Number of siblings/spouses aboard
    parch: int   # Number of parents/children aboard
    fare: float  # Ticket fare
    family_size: int  # Total family size (sibsp + parch + 1)
    sex_encoded: int  # Sex encoded (0=female, 1=male)
    embarked_encoded: int  # Port of embarkation encoded (0=C, 1=Q, 2=S)
    adult_male_encoded: int  # Adult male encoded (0=no, 1=yes)
    
    class Config:
        # Example for API documentation
        schema_extra = {
            "example": {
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
        }

# Define output schema
class PredictionResult(BaseModel):
    """Output schema for prediction results"""
    survived: bool
    survival_probability: float
    message: str
    confidence: str

@app.get("/")
async def root():
    """Health check endpoint"""
    return {"message": "Titanic Survival Prediction API is running!"}

@app.get("/health")
async def health_check():
    """Detailed health check"""
    model_status = "loaded" if model is not None else "not loaded"
    return {
        "status": "healthy",
        "model_status": model_status,
        "features": features if features else "not loaded"
    }

@app.post("/predict", response_model=PredictionResult)
async def predict_survival(passenger: PassengerData) -> PredictionResult:
    """
    Predict passenger survival based on input features
    
    Args:
        passenger: PassengerData object with all required features
        
    Returns:
        PredictionResult with survival prediction and probability
    """
    
    # Check if model is loaded
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Convert input to DataFrame
        input_data = pd.DataFrame([passenger.dict()])
        
        # Ensure feature order matches training data
        input_data = input_data[features]
        
        # Make prediction
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]
        
        # Determine confidence level
        confidence = "high" if abs(probability - 0.5) > 0.3 else "medium" if abs(probability - 0.5) > 0.1 else "low"
        
        # Create response
        result = PredictionResult(
            survived=bool(prediction),
            survival_probability=round(float(probability), 4),
            message="Survived" if prediction else "Did not survive",
            confidence=confidence
        )
        
        return result
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction error: {str(e)}")

@app.post("/predict_batch")
async def predict_batch(passengers: list[PassengerData]) -> list[PredictionResult]:
    """
    Predict survival for multiple passengers
    
    Args:
        passengers: List of PassengerData objects
        
    Returns:
        List of PredictionResult objects
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        results = []
        for passenger in passengers:
            # Convert to DataFrame and predict
            input_data = pd.DataFrame([passenger.dict()])[features]
            prediction = model.predict(input_data)[0]
            probability = model.predict_proba(input_data)[0][1]
            
            confidence = "high" if abs(probability - 0.5) > 0.3 else "medium" if abs(probability - 0.5) > 0.1 else "low"
            
            result = PredictionResult(
                survived=bool(prediction),
                survival_probability=round(float(probability), 4),
                message="Survived" if prediction else "Did not survive",
                confidence=confidence
            )
            results.append(result)
            
        return results
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Batch prediction error: {str(e)}")

@app.get("/model_info")
async def get_model_info() -> Dict:
    """Get information about the loaded model"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "model_type": str(type(model).__name__),
        "features": features,
        "n_features": len(features) if features else 0,
        "model_params": model.get_params() if hasattr(model, 'get_params') else "N/A"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
