# 🏠 Housing Price Prediction System

A machine learning-based housing price prediction system that uses regression models to forecast property values. This project includes both a Jupyter notebook for model development and a Streamlit web application for interactive predictions.

## 📋 Project Overview

This system predicts housing prices based on various property characteristics using a preprocessed linear regression model. It leverages the California housing dataset and implements a complete ML pipeline with data preprocessing, model training, and evaluation.

## 🎯 Features

- **Machine Learning Model**: Linear Regression with sklearn Pipeline
- **Data Preprocessing**: Automated feature scaling and categorical encoding
- **Interactive Web Interface**: Streamlit app for real-time predictions
- **Model Evaluation**: Comprehensive metrics including R² score and RMSE
- **Jupyter Notebook**: Complete workflow from data loading to model deployment

## 📁 Project Structure

```
Housing Price Prediction System/
├── app.py                          # Streamlit web application
├── housing_price_model.pkl         # Trained model (generated after running notebook)
├── Dataset/
│   └── housing.csv                 # California housing dataset
├── Notebooks/
│   └── prediction_system.ipynb      # Model training and evaluation notebook
└── README.md                        # Project documentation
```

## 🚀 Getting Started

### Prerequisites

- Python 3.7 or higher
- pip (Python package manager)

### Installation

1. **Clone or download this project**

2. **Install required dependencies**:
```bash
pip install pandas scikit-learn joblib streamlit numpy
```

### Running the Model Training

1. **Open the Jupyter notebook**: `Notebooks/prediction_system.ipynb`
2. **Run all cells** to train the model and generate `housing_price_model.pkl`
3. The notebook will display model performance metrics (R² and RMSE)

### Running the Web Application

1. **Ensure the model is trained** and `housing_price_model.pkl` exists
2. **Start the Streamlit app**:
```bash
streamlit run app.py
```
3. **Open your browser** at `http://localhost:8501`
4. **Adjust housing features** in the sidebar to get price predictions

## 📊 Input Features

The prediction model uses the following features:

| Feature | Type | Range/Options |
|---------|------|---------------|
| Housing Median Age | Numerical | 1-60 years |
| Total Rooms | Numerical | 100-40,000 |
| Total Bedrooms | Numerical | 10-10,000 |
| Population | Numerical | 10-50,000 |
| Households | Numerical | 5-20,000 |
| Median Income | Numerical | $5,000-$150,000 |
| Ocean Proximity | Categorical | <1H OCEAN, INLAND, ISLAND, NEAR BAY, NEAR OCEAN |

## 🤖 Model Details

### Pipeline Architecture

The model uses a scikit-learn `Pipeline` with `ColumnTransformer` for preprocessing:

- **Numerical Features**: StandardScaler normalization
- **Categorical Features**: OneHotEncoder for encoding
- **Regression Model**: Linear Regression

### Performance Metrics

The trained model evaluates performance using:
- **R² Score**: Coefficient of determination (closer to 1 is better)
- **RMSE**: Root Mean Squared Error (lower is better)

Both metrics are calculated separately for training and test datasets.

## 📝 Dataset

The project uses the **California Housing Dataset** which includes:
- 20,640 housing records
- Features describing housing characteristics
- Target variable: Median house values in $100,000s

## 🔧 Model Training Process

The notebook (`prediction_system.ipynb`) performs the following steps:

1. Load and explore the housing dataset
2. Separate features (X) and target variable (y)
3. Preprocess data:
   - Identify numerical and categorical columns
   - Create ColumnTransformer with appropriate scalers/encoders
   - Build preprocessing pipeline
4. Train Linear Regression model
5. Evaluate on train/test sets
6. Save trained model as `housing_price_model.pkl`
7. Make sample predictions on new data

## 💡 Usage Examples

### In Streamlit App

1. Adjust the housing features using sidebar controls
2. View the input metrics in the main area
3. Get the predicted price automatically

### In Jupyter Notebook

Create sample predictions:
```python
new_house = pd.DataFrame({
    'housing_median_age': [25],
    'total_rooms': [5000],
    'total_bedrooms': [800],
    'population': [1500],
    'households': [500],
    'median_income': [6.5],
    'ocean_proximity': ['<1H OCEAN']
})

predicted_price = model_pipeline.predict(new_house)
```

## 📦 Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| pandas | Latest | Data manipulation and analysis |
| scikit-learn | Latest | Machine learning models and preprocessing |
| joblib | Latest | Model serialization |
| streamlit | Latest | Web application framework |
| numpy | Latest | Numerical computing |

## ⚙️ Configuration

The Streamlit app is configured with:
- **Page Title**: "Housing Price Predictor"
- **Layout**: Centered layout for optimal display
- **Model File**: `housing_price_model.pkl` (must exist in project root)

## 🐛 Troubleshooting

**Issue**: "Model file not found" error
- **Solution**: Ensure you've run all cells in the notebook to generate `housing_price_model.pkl`

**Issue**: Module not found errors
- **Solution**: Reinstall dependencies with `pip install -r requirements.txt`

**Issue**: Port 8501 already in use
- **Solution**: Run `streamlit run app.py --server.port 8502` to use a different port

## 🔮 Future Enhancements

- Add more advanced models (Random Forest, XGBoost, etc.)
- Include model comparison and selection
- Add price range predictions with confidence intervals
- Implement cross-validation for better model evaluation
- Add data visualization dashboards
- Deploy to cloud platforms (Heroku, AWS, etc.)

## 📄 License

This project is open source and available under the MIT License.

## 👤 Author

Created by [MohammadAsad](https://github.com/MohammadAsad123) as a machine learning demonstration project.

---

**Last Updated**: March 2026
