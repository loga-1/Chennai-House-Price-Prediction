import streamlit as st
import pandas as pd
import joblib

# Load Trained Model
model = joblib.load("models/house_price_model.pkl")

# Load Scaler
scaler = joblib.load("models/scaler.pkl")

st.title("Chennai House Price Prediction")

st.write("Predict House Prices in Chennai Using Machine Learning")



# Load Dataset
df = pd.read_csv("dataset/chennai_house_price_sample.csv")

# User Input
st.subheader("Enter House Details")

location = st.selectbox(
    "Select Location",
    sorted(df["Location"].unique())
)

area = st.number_input("Area (Sqft)", min_value=300, max_value=10000, value=1000)

bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=2)

bathrooms = st.number_input("Bathrooms", min_value=1, max_value=10, value=2)

floors = st.number_input("Floors", min_value=1, max_value=10, value=1)

parking = st.number_input("Parking", min_value=0, max_value=5, value=1)

property_age = st.number_input("Property Age", min_value=0, max_value=100, value=5)

property_type = st.selectbox(
    "Property Type",
    sorted(df["Property_Type"].unique())
)


# Prepare Input Data

input_data = pd.DataFrame({
    "Location": [location],
    "Area_Sqft": [area],
    "Bedrooms": [bedrooms],
    "Bathrooms": [bathrooms],
    "Floors": [floors],
    "Parking": [parking],
    "Property_Age": [property_age],
    "Property_Type": [property_type]
})

# One-Hot Encoding
encoded_data = pd.get_dummies(
    input_data,
    columns=["Location", "Property_Type"],
    dtype=int
)

# Match Training Features
training_features = pd.get_dummies(
    df.drop("Price_INR", axis=1),
    columns=["Location", "Property_Type"],
    dtype=int
)

encoded_data = encoded_data.reindex(
    columns=training_features.columns,
    fill_value=0
)

# Predict Button
if st.button("Predict House Price"):

    scaled_input = scaler.transform(encoded_data)

    predicted_price = model.predict(scaled_input)

    st.success(
        f"Estimated House Price: ₹{predicted_price[0]:,.2f}"
    )