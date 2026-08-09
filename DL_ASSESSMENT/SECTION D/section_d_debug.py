import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler

from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical


# ============================================
# 1. Generate Synthetic Dataset
# ============================================

np.random.seed(42)

n_samples = 600

# Three numeric features
order_value = np.random.uniform(100, 2000, n_samples)
distance = np.random.uniform(1, 50, n_samples)
temperature = np.random.uniform(10, 45, n_samples)


# ============================================
# 2. Create Priority Classes
# ============================================

priority_score = (
    0.4 * order_value
    + 10 * distance
    + 2 * temperature
    + np.random.normal(0, 50, n_samples)
)

low_threshold = np.percentile(
    priority_score,
    33
)

high_threshold = np.percentile(
    priority_score,
    66
)

priority = np.where(
    priority_score <= low_threshold,
    0,
    np.where(
        priority_score <= high_threshold,
        1,
        2
    )
)


# ============================================
# 3. Create Feature Matrix
# ============================================

X = np.column_stack([
    order_value,
    distance,
    temperature
])


# ============================================
# STEP 2 FIX:
# Feature Scaling
# ============================================

scaler = StandardScaler()

X = scaler.fit_transform(X)


# ============================================
# One-Hot Encode Target
# ============================================

y = to_categorical(
    priority,
    num_classes=3
)


# ============================================
# 4. Build Keras Sequential Model
# ============================================

model = Sequential([
    Dense(
        64,
        activation="relu",
        input_shape=(3,)
    ),

    Dense(
        32,
        activation="relu"
    ),

    Dense(
        3,
        activation="softmax"
    )
])


# ============================================
# 5. Compile Model
# ============================================

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)


# ============================================
# 6. Train for 20 Epochs
# ============================================

history = model.fit(
    X,
    y,
    epochs=20,
    validation_split=0.2,
    verbose=1
)


# ============================================
# 7. Print Accuracy Every Epoch
# ============================================

print(
    "\nTraining Accuracy After Each Epoch:"
)

for epoch, accuracy in enumerate(
    history.history["accuracy"],
    start=1
):

    print(
        f"Epoch {epoch}: "
        f"{accuracy:.4f}"
    )


# ============================================
# 8. Plot Training & Validation Loss
# ============================================

plt.figure(figsize=(12, 5))


# Training loss
plt.subplot(1, 2, 1)

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.title(
    "Training Loss"
)

plt.legend()


# Validation loss
plt.subplot(1, 2, 2)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.title(
    "Validation Loss"
)

plt.legend()


plt.tight_layout()

plt.show()


# ============================================
# 9. Save Model
# ============================================

model.save(
    "food_priority_model.keras"
)

print(
    "\nModel saved as food_priority_model.keras"
)


# ============================================
# 10. Reload Model
# ============================================

loaded_model = load_model(
    "food_priority_model.keras"
)

print(
    "Model reloaded successfully!"
)


# ============================================
# 11. Test Prediction
# ============================================

test_input = np.array([
    [800, 15, 25]
])


# Scale test input using
# the same scaler used during training

test_input = scaler.transform(
    test_input
)


prediction = loaded_model.predict(
    test_input,
    verbose=0
)


predicted_class = np.argmax(
    prediction
)


class_names = [
    "Low",
    "Medium",
    "High"
]


print(
    "\nPredicted Priority:",
    class_names[predicted_class]
)

print(
    "Confidence:",
    f"{prediction[0][predicted_class] * 100:.2f}%"
)