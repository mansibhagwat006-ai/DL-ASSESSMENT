import streamlit as st
import numpy as np
import joblib


# ============================================
# Requirement 1: Load Saved Model
# ============================================

@st.cache_resource
def load_model():
    try:
        model = joblib.load("delivery_model.pkl")
        return model
    except Exception as e:
        st.error(f"Failed to load the model: {e}")
        return None


# ============================================
# Streamlit App
# ============================================

st.title("🚚 Delivery Time Prediction")
st.write("Enter the order details to estimate the delivery time.")


# Load model
model = load_model()


# ============================================
# Requirement 2: Input Widgets
# ============================================

distance = st.slider(
    "Distance (km)",
    min_value=1,
    max_value=50,
    value=5
)

order_value = st.number_input(
    "Order Value (Rs)",
    min_value=0.0,
    value=500.0,
    step=50.0
)

time_of_day = st.selectbox(
    "Time of Day",
    ["Morning", "Afternoon", "Evening", "Night"]
)


# ============================================
# Requirement 3: Prediction
# ============================================

if st.button("Predict Delivery Time"):

    try:

        # Encode time of day
        time_encoding = {
            "Morning": 0,
            "Afternoon": 1,
            "Evening": 2,
            "Night": 3
        }

        time_value = time_encoding[time_of_day]

        # Assemble feature array
        features = np.array([
            [distance, order_value, time_value]
        ])

        # Check whether model loaded successfully
        if model is None:
            st.error("The delivery model could not be loaded.")
        else:

            # Make prediction
            prediction = model.predict(features)

            predicted_time = prediction[0]

            st.success(
                f"Estimated Delivery Time: {predicted_time:.2f} minutes"
            )

    # ========================================
    # Requirement 4: Error Handling
    # ========================================

    except ValueError as e:
        st.error(
            f"Invalid input value. Please check your inputs: {e}"
        )

    except Exception as e:
        st.error(
            f"An error occurred while making the prediction: {e}"
        )