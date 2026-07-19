import streamlit as st
import pandas as pd
import pickle

# -------------------------------
# Load trained pipeline
# -------------------------------
pipeline = pickle.load(open("best_pipeline.pkl", "rb"))

# -------------------------------
# Page config
# -------------------------------
st.set_page_config(page_title="Swiggy Delivery Time Prediction", layout="wide")

st.title("🚚 Swiggy Delivery Time Prediction")
st.markdown("Predict the estimated delivery time of a Swiggy order using your trained XGBoost pipeline.")

# -------------------------------
# Input form
# -------------------------------
st.sidebar.header("Order Details")

# Numeric inputs
age = st.sidebar.number_input("Delivery Partner Age", min_value=18, max_value=60, value=30)
ratings = st.sidebar.number_input("Ratings", min_value=1.0, max_value=5.0, value=4.5, step=0.1)
vehicle_condition = st.sidebar.number_input("Vehicle Condition", min_value=0, max_value=3, value=2)
multiple_deliveries = st.sidebar.number_input("Multiple Deliveries", min_value=0, max_value=5, value=1)
pickup_time_minutes = st.sidebar.number_input("Pickup Time (minutes)", min_value=0, max_value=60, value=15)
distance = st.sidebar.number_input("Distance (km)", min_value=0.0, max_value=50.0, value=5.0, step=0.1)

order_day = st.sidebar.number_input("Order Day", min_value=1, max_value=31, value=15)
order_month = st.sidebar.number_input("Order Month", min_value=1, max_value=12, value=6)
order_time_hour = st.sidebar.number_input("Order Hour", min_value=0, max_value=23, value=19)

# Categorical inputs
weather = st.sidebar.selectbox("Weather", [
    "cloudy", "fog", "sandstorms", "stormy", "sunny", "windy"
])

traffic = st.sidebar.selectbox("Traffic", [
    "high", "jam", "low", "medium"
])

type_of_order = st.sidebar.selectbox("Type of Order", [
    "buffet", "drinks", "meal", "snack"
])

type_of_vehicle = st.sidebar.selectbox("Type of Vehicle", [
    "bicycle", "electric_scooter", "motorcycle", "scooter"
])

festival = st.sidebar.selectbox("Festival", [
    "no", "yes"
])

city_type = st.sidebar.selectbox("City Type", [
    "metropolitian", "semi-urban", "urban"
])

city_name = st.sidebar.selectbox("City Name", [
    "AGR", "ALH", "AURG", "BANG", "BHP", "CHEN", "COIMB", "DEH",
    "GOA", "HYD", "INDO", "JAP", "KNP", "KOC", "KOL", "LUDH",
    "MUM", "MYS", "PUNE", "RANCHI", "SUR", "VAD"
])

order_day_of_week = st.sidebar.selectbox("Day of Week", [
    "friday", "monday", "saturday", "sunday",
    "thursday", "tuesday", "wednesday"
])

order_time_of_day = st.sidebar.selectbox("Time of Day", [
    "after_midnight", "afternoon", "evening", "morning", "night"
])

# -------------------------------
# Derived features
# -------------------------------
Peak_Hour = 1 if order_time_hour in [11, 12, 13, 18, 19, 20, 21] else 0
is_weekend = 1 if order_day_of_week in ["saturday", "sunday"] else 0

# Delivery_Load was engineered in your notebook
if multiple_deliveries == 0:
    Delivery_Load = "low"
elif multiple_deliveries == 1:
    Delivery_Load = "medium"
else:
    Delivery_Load = "high"

# -------------------------------
# Create input dataframe
# -------------------------------
input_df = pd.DataFrame({
    "age": [age],
    "ratings": [ratings],
    "weather": [weather],
    "traffic": [traffic],
    "vehicle_condition": [vehicle_condition],
    "type_of_order": [type_of_order],
    "type_of_vehicle": [type_of_vehicle],
    "multiple_deliveries": [multiple_deliveries],
    "festival": [festival],
    "city_type": [city_type],
    "city_name": [city_name],
    "order_day": [order_day],
    "order_month": [order_month],
    "order_day_of_week": [order_day_of_week],
    "is_weekend": [is_weekend],
    "pickup_time_minutes": [pickup_time_minutes],
    "order_time_hour": [order_time_hour],
    "order_time_of_day": [order_time_of_day],
    "distance": [distance],
    "Peak_Hour": [Peak_Hour],
    "Delivery_Load": [Delivery_Load]
})

# -------------------------------
# Prediction
# -------------------------------
if st.button("Predict Delivery Time"):
    try:
        prediction = pipeline.predict(input_df)
        st.success(f"Estimated Delivery Time: {prediction[0]:.2f} minutes")

        st.subheader("Input Features")
        st.dataframe(input_df)
    except Exception as e:
        st.error(f"Error during prediction: {e}")