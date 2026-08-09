
import streamlit as st
import pandas as pd

st.set_page_config(page_title = "Delivery Summary Dashboard", layout = "wide")
st.title("Delivery Summary Dashboard")

# ---------- Requirement 1: File uploader + placeholder ----------
uploaded_file = st.file_uploader("sample_delivery_data.csv",type = ["csv"])

if uploaded_file is None:
    st.info("Please upload a delivery data file to see the dashboard.")
    st.stop()

df = pd.read_csv(uploaded_file)

required_cols= {"city","restaurant","delivery_time_minutes","order_value" }

missing_cols = required_cols - set(df.columns)
if missing_cols:
    st.error(f"Uploaded CSV is missing required columns:{','.join(missing_cols)}")
    st.stop()

# ---------- Requirement 3: Sidebar city filter ----------
cities = sorted(df["city"].dropna().unique())
selected_cities = st.sidebar.selectbox("Select City",cities)

filtered_df = df[df["city"]==selected_cities]

# ---------- Requirement 2: Metric cards (based on filtered data) ----------
total_orders = len(filtered_df)
avg_delivery_time = filtered_df["delivery_time_minutes"].mean() if total_orders else 0
total_revenue = filtered_df["order_value"].sum() if total_orders else 0


col1 , col2 , col3 = st.columns(3)
col1.metric("Total Orders",f"{total_orders}")
col2.metric("Average Delivery Time(Minutes)",f"{avg_delivery_time:.1f}")
col3.metric("Total Revenue", f"{total_revenue:.0f}")

st.divider()

# ---------- Requirement 4: Bar chart of orders per restaurant ----------
st.subheader(f"Order Count per Restaurant - {selected_cities}")

if total_orders == 0 :
    st.warning("No order found for the selected city.")
else:
    orders_per_restaurant = (
        filtered_df.groupby("restaurant")["order_value"]
        .count()
        .rename("order_count")
        .sort_values(ascending = False)
    )

st.bar_chart(orders_per_restaurant)