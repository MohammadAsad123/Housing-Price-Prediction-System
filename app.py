import streamlit as st
import pandas as pd
import joblib
import os

# Set page config
st.set_page_config(page_title="Housing Price Predictor", layout="centered")

# Title and description
st.title("🏠 Housing Price Prediction System")
st.markdown("Predict housing prices based on various features using machine learning.")

# Load the trained model
model_path = r"housing_price_model.pkl"
if os.path.exists(model_path):
    model = joblib.load(model_path)
else:
    st.error("Model file not found. Please train and save the model first.")
    st.stop()

# Create sidebar for user inputs
st.sidebar.header("Enter House Features")

# Numerical inputs
housing_median_age = st.sidebar.slider(
    "Housing Median Age (years)", 
    min_value=1, 
    max_value=60, 
    value=25,
    step=1
)

total_rooms = st.sidebar.number_input(
    "Total Rooms", 
    min_value=100, 
    max_value=40000, 
    value=5000
)

total_bedrooms = st.sidebar.number_input(
    "Total Bedrooms", 
    min_value=10, 
    max_value=10000, 
    value=800
)

population = st.sidebar.number_input(
    "Population", 
    min_value=10, 
    max_value=50000, 
    value=1500
)

households = st.sidebar.number_input(
    "Households", 
    min_value=5, 
    max_value=20000, 
    value=500
)

median_income = st.sidebar.slider(
    "Median Income (in $10,000s)", 
    min_value=0.5, 
    max_value=15.0, 
    value=6.5,
    step=0.1
)

# Categorical input
ocean_proximity = st.sidebar.selectbox(
    "Ocean Proximity",
    ["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"]
)

# Create DataFrame for prediction
input_data = pd.DataFrame({
    'housing_median_age': [housing_median_age],
    'total_rooms': [total_rooms],
    'total_bedrooms': [total_bedrooms],
    'population': [population],
    'households': [households],
    'median_income': [median_income],
    'ocean_proximity': [ocean_proximity]
})

# Display input features
st.subheader("📋 Input Features")
col1, col2 = st.columns(2)

with col1:
    st.metric("Housing Age", f"{housing_median_age} years")
    st.metric("Total Rooms", f"{total_rooms}")
    st.metric("Total Bedrooms", f"{total_bedrooms}")

with col2:
    st.metric("Population", f"{population}")
    st.metric("Households", f"{households}")
    st.metric("Median Income", f"${median_income * 10000:,.0f}")

st.write(f"**Ocean Proximity:** {ocean_proximity}")

# Make prediction
if st.button("🔮 Predict Price", use_container_width=True):
    predicted_price = model.predict(input_data)[0]
    
    # Display prediction
    st.success("✅ Prediction Complete!")
    
    # Display in a nice format
    st.metric(
        label="Predicted Housing Price",
        value=f"${predicted_price:,.2f}",
        delta=None
    )
    
    # Show input dataframe summary
    st.subheader("📊 Summary")
    st.dataframe(input_data, use_container_width=True)
    
    st.info(f"The model predicts that a house with these features would cost approximately **${predicted_price:,.2f}**")
