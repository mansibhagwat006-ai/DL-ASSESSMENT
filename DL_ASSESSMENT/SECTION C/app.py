import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import tensorflow as tf
import joblib
import io


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Food Delivery Intelligence",
    page_icon="🍔",
    layout="wide"
)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():
    try:
        model = tf.keras.models.load_model("demand_model.keras")
        return model
    except Exception as e:
        return None


@st.cache_resource
def load_scaler():
    try:
        scaler = joblib.load("demand_scaler.pkl")
        return scaler
    except Exception:
        return None


model = load_model()
scaler = load_scaler()


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("🍔 Food Delivery Intelligence")

page = st.sidebar.radio(
    "Navigate",
    [
        "Home",
        "Data Explorer",
        "Demand Predictor",
        "Model Info"
    ]
)


# ============================================================
# HOME PAGE
# ============================================================

if page == "Home":

    st.title("🍔 Food Delivery Intelligence Dashboard")

    st.subheader("End-to-End Food Delivery Analytics Platform")

    st.write(
        """
        This platform combines interactive food delivery data exploration,
        deep learning demand prediction, data visualization, and model
        transparency into a single Streamlit application.
        """
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "📊 Data Explorer",
            "Interactive"
        )

    with col2:
        st.metric(
            "🧠 Demand Prediction",
            "ANN Powered"
        )

    with col3:
        st.metric(
            "📈 Model Transparency",
            "Enabled"
        )

    st.divider()

    st.subheader("Available Features")

    st.markdown(
        """
        ### 📊 Data Explorer
        Upload a delivery CSV and explore order volume,
        delivery times, and revenue.

        ### 🧠 Demand Predictor
        Use the trained Keras ANN to predict Low, Medium,
        or High food delivery demand.

        ### 🔍 Model Info
        Explore the neural network architecture, parameters,
        and training history.
        """
    )


# ============================================================
# DATA EXPLORER PAGE
# ============================================================

elif page == "Data Explorer":

    st.title("📊 Data Explorer")

    st.write(
        "Upload a CSV file containing food delivery data."
    )

    uploaded_file = st.file_uploader(
        "Upload Delivery CSV",
        type=["csv"]
    )

    if uploaded_file is None:

        st.warning(
            "Please upload a CSV file to explore the data."
        )

    else:

        try:

            df = pd.read_csv(uploaded_file)

            st.success(
                f"Successfully loaded {len(df)} orders."
            )

            st.subheader("Dataset Preview")

            st.dataframe(
                df.head(10),
                use_container_width=True
            )

            # ------------------------------------------------
            # COLUMN DETECTION
            # ------------------------------------------------

            columns_lower = {
                col.lower(): col
                for col in df.columns
            }

            # Find relevant columns
            hour_col = None
            delivery_col = None
            restaurant_col = None
            revenue_col = None

            for key, original in columns_lower.items():

                if "hour" in key or "time_of_day" in key:
                    hour_col = original

                if (
                    "delivery" in key
                    and "time" in key
                ):
                    delivery_col = original

                if "restaurant" in key:
                    restaurant_col = original

                if (
                    "revenue" in key
                    or "order_value" in key
                    or "price" in key
                    or "amount" in key
                ):
                    revenue_col = original


            # ------------------------------------------------
            # SUMMARY STATISTICS
            # ------------------------------------------------

            st.subheader("📌 Summary Statistics")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Total Orders",
                    len(df)
                )

            with col2:

                if delivery_col is not None:

                    avg_delivery = pd.to_numeric(
                        df[delivery_col],
                        errors="coerce"
                    ).mean()

                    st.metric(
                        "Average Delivery Time",
                        f"{avg_delivery:.2f} min"
                    )

                else:

                    st.warning(
                        "Delivery time column not found."
                    )

            with col3:

                if revenue_col is not None:

                    revenue = pd.to_numeric(
                        df[revenue_col],
                        errors="coerce"
                    ).sum()

                    st.metric(
                        "Total Revenue",
                        f"₹{revenue:,.2f}"
                    )

                else:

                    st.warning(
                        "Revenue column not found."
                    )


            # ------------------------------------------------
            # CHART 1: HOURLY ORDER VOLUME
            # ------------------------------------------------

            st.subheader("📈 Hourly Order Volume")

            if hour_col is not None:

                hourly_orders = (
                    df.groupby(hour_col)
                    .size()
                    .reset_index(name="Order Volume")
                )

                fig_hourly = px.line(
                    hourly_orders,
                    x=hour_col,
                    y="Order Volume",
                    markers=True,
                    title="Orders by Hour"
                )

                fig_hourly.update_layout(
                    xaxis_title="Hour of Day",
                    yaxis_title="Number of Orders"
                )

                st.plotly_chart(
                    fig_hourly,
                    use_container_width=True
                )

            else:

                st.warning(
                    "An hour/time column was not found in the CSV."
                )


            # ------------------------------------------------
            # CHART 2: DELIVERY TIME BY RESTAURANT
            # ------------------------------------------------

            st.subheader(
                "🍽️ Delivery Time Distribution by Restaurant"
            )

            if (
                restaurant_col is not None
                and delivery_col is not None
            ):

                chart_df = df[
                    [
                        restaurant_col,
                        delivery_col
                    ]
                ].copy()

                chart_df[delivery_col] = pd.to_numeric(
                    chart_df[delivery_col],
                    errors="coerce"
                )

                chart_df = chart_df.dropna()

                fig_restaurant = px.box(
                    chart_df,
                    x=restaurant_col,
                    y=delivery_col,
                    title="Delivery Time Distribution by Restaurant"
                )

                fig_restaurant.update_layout(
                    xaxis_title="Restaurant",
                    yaxis_title="Delivery Time (minutes)"
                )

                st.plotly_chart(
                    fig_restaurant,
                    use_container_width=True
                )

            else:

                st.warning(
                    "Restaurant or delivery time column not found."
                )


        except Exception as e:

            st.error(
                f"Could not process the uploaded CSV: {e}"
            )


# ============================================================
# DEMAND PREDICTOR PAGE
# ============================================================

elif page == "Demand Predictor":

    st.title("🧠 Demand Predictor")

    st.write(
        "Predict food delivery demand using the trained Keras ANN."
    )

    if model is None:

        st.error(
            "Demand model could not be loaded. "
            "Make sure demand_model.keras exists."
        )

    else:

        # ----------------------------------------------------
        # INPUTS
        # ----------------------------------------------------

        hour = st.slider(
            "Hour of Day",
            min_value=0,
            max_value=23,
            value=12
        )

        days = [
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday",
            "Saturday",
            "Sunday"
        ]

        selected_day = st.selectbox(
            "Day of Week",
            days
        )

        temperature = st.number_input(
            "Temperature (°C)",
            min_value=10.0,
            max_value=45.0,
            value=25.0,
            step=0.5
        )

        day_number = days.index(selected_day)


        # ----------------------------------------------------
        # PREDICT
        # ----------------------------------------------------

        if st.button("🔮 Predict Demand"):

            try:

                # Create input array
                input_data = np.array(
                    [[
                        hour,
                        day_number,
                        temperature
                    ]],
                    dtype=float
                )

                # Ensure shape is (1, 3)
                input_data = input_data.reshape(1, 3)

                # Apply scaler if available
                if scaler is not None:
                    input_data = scaler.transform(
                        input_data
                    )

                # Prediction
                probabilities = model.predict(
                    input_data,
                    verbose=0
                )[0]

                classes = [
                    "Low",
                    "Medium",
                    "High"
                ]

                predicted_index = np.argmax(
                    probabilities
                )

                predicted_class = classes[
                    predicted_index
                ]

                confidence = (
                    probabilities[predicted_index]
                    * 100
                )


                # ------------------------------------------------
                # DISPLAY RESULT
                # ------------------------------------------------

                if predicted_class == "High":

                    st.warning(
                        f"High Demand — "
                        f"{confidence:.2f}% confidence"
                    )

                else:

                    st.success(
                        f"{predicted_class} Demand — "
                        f"{confidence:.2f}% confidence"
                    )


                # ------------------------------------------------
                # PROBABILITY CHART
                # ------------------------------------------------

                probability_df = pd.DataFrame({
                    "Demand Class": classes,
                    "Confidence": probabilities
                })

                fig = px.bar(
                    probability_df,
                    x="Demand Class",
                    y="Confidence",
                    text=[
                        f"{p * 100:.2f}%"
                        for p in probabilities
                    ],
                    title="Demand Prediction Confidence"
                )

                fig.update_yaxes(
                    range=[0, 1],
                    tickformat=".0%"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )


            except ValueError as e:

                st.error(
                    f"Invalid input: {e}"
                )

            except Exception as e:

                st.error(
                    f"Prediction failed: {e}"
                )


# ============================================================
# MODEL INFO PAGE
# ============================================================

elif page == "Model Info":

    st.title("🔍 Model Information")

    if model is None:

        st.error(
            "Model could not be loaded. "
            "Make sure demand_model.keras exists."
        )

    else:

        st.subheader("Neural Network Architecture")

        # ----------------------------------------------------
        # MODEL ARCHITECTURE TABLE
        # ----------------------------------------------------

        architecture = []

        for layer in model.layers:

            try:
                output_shape = str(
                    layer.output.shape
                )
            except Exception:
                output_shape = "N/A"

            architecture.append({
                "Layer Name": layer.name,
                "Layer Type": layer.__class__.__name__,
                "Output Shape": output_shape,
                "Parameters": layer.count_params()
            })

        architecture_df = pd.DataFrame(
            architecture
        )

        st.dataframe(
            architecture_df,
            use_container_width=True,
            hide_index=True
        )

        st.metric(
            "Total Parameters",
            f"{model.count_params():,}"
        )


        # ----------------------------------------------------
        # MODEL SUMMARY
        # ----------------------------------------------------

        st.subheader("Model Summary")

        summary_buffer = io.StringIO()

        model.summary(
            print_fn=lambda x:
            summary_buffer.write(x + "\n")
        )

        st.code(
            summary_buffer.getvalue(),
            language="text"
        )


        # ----------------------------------------------------
        # TRAINING HISTORY
        # ----------------------------------------------------

        st.subheader("📈 Training History")

        st.info(
            """
            To display your actual training accuracy and loss
            curves, save the History object from Task 3 as a
            file such as training_history.pkl.
            """
        )

        try:

            history_data = joblib.load(
                "training_history.pkl"
            )

            history = history_data.history

            # Accuracy chart
            if (
                "accuracy" in history
                and "val_accuracy" in history
            ):

                accuracy_df = pd.DataFrame({
                    "Epoch": range(
                        1,
                        len(history["accuracy"]) + 1
                    ),
                    "Training Accuracy":
                        history["accuracy"],
                    "Validation Accuracy":
                        history["val_accuracy"]
                })

                fig_accuracy = px.line(
                    accuracy_df,
                    x="Epoch",
                    y=[
                        "Training Accuracy",
                        "Validation Accuracy"
                    ],
                    markers=True,
                    title="Training vs Validation Accuracy"
                )

                fig_accuracy.update_layout(
                    xaxis_title="Epoch",
                    yaxis_title="Accuracy"
                )

                st.plotly_chart(
                    fig_accuracy,
                    use_container_width=True
                )


            # Loss chart
            if (
                "loss" in history
                and "val_loss" in history
            ):

                loss_df = pd.DataFrame({
                    "Epoch": range(
                        1,
                        len(history["loss"]) + 1
                    ),
                    "Training Loss":
                        history["loss"],
                    "Validation Loss":
                        history["val_loss"]
                })

                fig_loss = px.line(
                    loss_df,
                    x="Epoch",
                    y=[
                        "Training Loss",
                        "Validation Loss"
                    ],
                    markers=True,
                    title="Training vs Validation Loss"
                )

                fig_loss.update_layout(
                    xaxis_title="Epoch",
                    yaxis_title="Loss"
                )

                st.plotly_chart(
                    fig_loss,
                    use_container_width=True
                )

        except FileNotFoundError:

            st.warning(
                "training_history.pkl was not found. "
                "Save the History object from Task 3 to "
                "display the training charts."
            )

        except Exception as e:

            st.error(
                f"Could not load training history: {e}"
            )