
# SALES PREDICTION USING MACHINE LEARNING
# Algorithm: Linear Regression

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score


# 1. Load Dataset
data_file = Path(__file__).resolve().parent / "superstore.csv"
if not data_file.is_file():
    data_file = data_file.with_name("superstore.csv.csv")

if not data_file.is_file():
    raise FileNotFoundError(
        f"Dataset not found next to this script. Expected "
        f"'superstore.csv' or 'superstore.csv.csv' in {data_file.parent}"
    )

data = pd.read_csv(data_file, encoding="latin1")

print("\nDATASET LOADED SUCCESSFULLY")
print(data.head())


# 2. Data Cleaning
data = data.drop_duplicates()

data["Quantity"] = pd.to_numeric(
    data["Quantity"], errors="coerce"
)

data["Discount"] = pd.to_numeric(
    data["Discount"], errors="coerce"
)

data["Sales"] = pd.to_numeric(
    data["Sales"], errors="coerce"
)

data = data.dropna(
    subset=["Quantity", "Discount", "Sales"]
)

data = data[
    (data["Quantity"] > 0) &
    (data["Discount"] >= 0) &
    (data["Sales"] >= 0)
]

print("\nDATA CLEANING COMPLETED")
print("Cleaned Dataset:")
print(data[["Quantity", "Discount", "Sales"]].head())


# 3. Feature Selection
X = data[["Quantity", "Discount"]]
y = data["Sales"]


# 4. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTRAINING DATA:", len(X_train))
print("TESTING DATA:", len(X_test))


# 5. Create and Train Model
model = LinearRegression()

model.fit(X_train, y_train)

print("\nMODEL TRAINED SUCCESSFULLY")


# 6. Predict Sales
y_pred = model.predict(X_test)


# 7. Actual vs Predicted
results = pd.DataFrame({
    "Actual Sales": y_test.values,
    "Predicted Sales": y_pred
})

print("\nACTUAL VS PREDICTED SALES")
print(results.head(10).round(2))


# 8. Model Evaluation
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nMODEL EVALUATION")
print("Mean Absolute Error:", round(mae, 2))
print("R2 Score:", round(r2, 4))


# 9. Graph
plt.figure(figsize=(8, 5))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")

plt.tight_layout()
plt.show()


# 10. New Order Prediction
new_order = pd.DataFrame({
    "Quantity": [5],
    "Discount": [0.10]
})

predicted_sales = model.predict(new_order)

print("\nNEW ORDER DETAILS")
print(new_order)

print("\nPREDICTED SALES")
print(round(predicted_sales[0], 2))

print("\nPROJECT COMPLETED SUCCESSFULLY")
