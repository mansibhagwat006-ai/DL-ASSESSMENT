import streamlit as st
import tensorflow as tf
import numpy as np
import plotly.express as px


# ============================================
# Requirement 1: Load Trained Keras Model
# ============================================

@st.cache_resource
def load_model():
    try:
        model = tf.keras.models.load_model("demand_model.keras")
        return model
    except Exception as e:
        st.error(f"Failed to load the model: {e}")
        return None


# ============================================
# Streamlit Page
# ============================================

st.set_page_config(
    page_title="Food Delivery Demand Prediction",
    page_icon="🍔",
    layout="centered"
)

st.title("🍔 Food Delivery Demand Prediction")
st.write(
    "Enter the time and temperature details "
    "to predict food delivery demand."
)


# Load model
model = load_model()


# ============================================
# Requirement 2: Input Widgets
# ============================================

hour_of_day = st.slider(
    "Hour of Day",
    min_value=0,
    max_value=23,
    value=12
)

day_names = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday"
]

day_of_week = st.selectbox(
    "Day of Week",
    day_names
)

temperature = st.number_input(
    "Temperature (°C)",
    min_value=10.0,
    max_value=45.0,
    value=25.0,
    step=0.5
)


# Encode day of week
day_encoding = {
    "Monday": 0,
    "Tuesday": 1,
    "Wednesday": 2,
    "Thursday": 3,
    "Friday": 4,
    "Saturday": 5,
    "Sunday": 6
}


# ============================================
# Requirement 3: Prediction
# ============================================

if st.button("Predict Demand"):

    try:

        if model is None:
            st.error("Demand model could not be loaded.")

        else:

            # Encode selected day
            day_value = day_encoding[day_of_week]

            # Assemble input
            input_data = np.array([
                [hour_of_day, day_value, temperature]
            ])

            # Ensure shape is (1, 3)
            input_data = input_data.reshape(1, 3)

            # Make prediction
            probabilities = model.predict(
                input_data,
                verbose=0
            )[0]

            # Find class with highest probability
            predicted_class = np.argmax(probabilities)

            # Class names
            class_names = [
                "Low",
                "Medium",
                "High"
            ]

            predicted_label = class_names[predicted_class]

            # Confidence percentage
            confidence = probabilities[predicted_class] * 100


            # ========================================
            # Display Prediction
            # ========================================

            if predicted_label == "High":

                st.warning(
                    f"Predicted Demand: {predicted_label} "
                    f"({confidence:.2f}% confidence)"
                )

            else:

                st.success(
                    f"Predicted Demand: {predicted_label} "
                    f"({confidence:.2f}% confidence)"
                )


            # ========================================
            # Requirement 4: Plotly Probability Chart
            # ========================================

            probability_data = {
                "Demand Class": class_names,
                "Probability": probabilities
            }

            fig = px.bar(
                probability_data,
                x="Demand Class",
                y="Probability",
                title="Demand Class Probabilities",
                labels={
                    "Probability": "Probability Score"
                },
                text=[
                    f"{p:.2%}"
                    for p in probabilities
                ]
            )

            fig.update_yaxes(
                range=[0, 1]
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    except ValueError as e:

        st.error(
            f"Invalid input value: {e}"
        )

    except Exception as e:

        st.error(
            f"Prediction error: {e}"
        )