import numpy as np
from sklearn.ensemble import RandomForestRegressor
import joblib

np.random.seed(42)

n_samples = 500

distance = np.random.uniform(1, 50, n_samples)
order_value = np.random.uniform(100, 2000, n_samples)
time_of_day = np.random.randint(0, 4, n_samples)

delivery_time = (
    10
    + 2 * distance
    - 0.002 * order_value
    + 5 * time_of_day
    + np.random.normal(0, 3, n_samples)
)

X = np.column_stack([
    distance,
    order_value,
    time_of_day
])

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X, delivery_time)

# Save the Random Forest model
joblib.dump(model, "delivery_model.pkl")

print("delivery_model.pkl created successfully!")