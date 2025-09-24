# Titanic Survival Prediction - Complete ML Project

A comprehensive machine learning project demonstrating the full pipeline from data preprocessing to model deployment with FastAPI.

## 🎯 Project Overview

This project predicts Titanic passenger survival using machine learning techniques and provides a RESTful API for real-time predictions.

- **Dataset**: Titanic passenger data (891 samples, 15+ features)
- **Task**: Binary classification (survival prediction)
- **Model**: Random Forest Classifier with hyperparameter tuning
- **Deployment**: FastAPI web service with automatic documentation

## 📁 Project Structure

```
proj/
├── ml_project.ipynb         # Complete Jupyter notebook
├── app.py                   # FastAPI application
├── test_api.py              # API testing script
├── requirements.txt         # Python dependencies
├── README.md               # Project documentation
├── titanic_model.pkl       # Trained model (generated)
└── features.pkl            # Feature list (generated)
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Jupyter Notebook

```bash
jupyter notebook ml_project.ipynb
```

This will:
- Load and explore the Titanic dataset
- Preprocess data (handle missing values, encode features)
- Train and evaluate a Random Forest model
- Perform hyperparameter tuning
- Save the trained model

### 3. Start the FastAPI Server

```bash
python app.py
```

The API will be available at `http://localhost:8000`

### 4. Test the API

Option 1 - Use the test script:
```bash
python test_api.py
```

Option 2 - Use cURL:
```bash
curl -X POST "http://localhost:8000/predict" \
-H "Content-Type: application/json" \
-d '{
    "pclass": 1,
    "age": 29.0,
    "sibsp": 0,
    "parch": 0,
    "fare": 75.0,
    "family_size": 1,
    "sex_encoded": 0,
    "embarked_encoded": 2,
    "adult_male_encoded": 0
}'
```

Option 3 - Interactive API docs:
Visit `http://localhost:8000/docs` for automatic API documentation

## 📊 Model Performance

- **Accuracy**: ~80%
- **F1 Score**: ~75%
- **Key Features**: Sex, fare, age (in order of importance)
- **Hyperparameter Tuning**: Optimized number of estimators

## 🛠️ API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Health check |
| `/health` | GET | Detailed health status |
| `/predict` | POST | Single passenger prediction |
| `/predict_batch` | POST | Multiple passenger predictions |
| `/model_info` | GET | Model information |
| `/docs` | GET | Interactive API documentation |

## 📝 Input Schema

```json
{
    "pclass": 1,              // Passenger class (1, 2, 3)
    "age": 29.0,              // Age in years
    "sibsp": 0,               // Siblings/spouses aboard
    "parch": 0,               // Parents/children aboard
    "fare": 75.0,             // Ticket fare
    "family_size": 1,         // Total family size
    "sex_encoded": 0,         // Sex (0=female, 1=male)
    "embarked_encoded": 2,    // Port (0=C, 1=Q, 2=S)
    "adult_male_encoded": 0   // Adult male (0=no, 1=yes)
}
```

## 📈 Key Design Decisions

1. **Missing Value Strategy**: Used median imputation for age (robust to outliers)
2. **Feature Engineering**: Created family_size and title features
3. **Model Choice**: Random Forest for interpretability and performance
4. **Hyperparameter Tuning**: Grid search on n_estimators
5. **API Design**: RESTful with Pydantic validation and error handling

## 🧪 Model Features

The model uses 9 engineered features:

1. `pclass` - Passenger class
2. `age` - Age (median-imputed)
3. `sibsp` - Siblings/spouses
4. `parch` - Parents/children
5. `fare` - Ticket fare
6. `family_size` - Engineered feature
7. `sex_encoded` - Gender encoding
8. `embarked_encoded` - Port encoding
9. `adult_male_encoded` - Adult male indicator

## 🔬 Results Summary

The Random Forest model achieved strong performance:
- Successfully handles class imbalance in survival data
- Feature importance aligns with historical knowledge
- Hyperparameter tuning improved F1 score by ~3%
- Robust predictions with confidence scoring

## 🚦 Production Considerations

For production deployment, consider:
- Add input data validation and sanitization
- Implement model versioning and A/B testing
- Add monitoring and logging
- Scale with load balancers and container orchestration
- Implement proper authentication and rate limiting

## 📚 Technologies Used

- **Data Processing**: Pandas, NumPy
- **Machine Learning**: Scikit-learn
- **Visualization**: Matplotlib, Seaborn
- **Web Framework**: FastAPI
- **Data Validation**: Pydantic
- **Development**: Jupyter, Python 3.8+

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📄 License

This project is open source and available under the MIT License.

---

**Note**: This project uses the Titanic dataset for educational purposes. The model is trained on historical data and should not be used for any real-world safety applications.
