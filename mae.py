import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

# House data
data = {
    "Area": [1000, 1200, 1500, 1800, 2000, 2200, 2500, 3000],
    "Price": [20, 25, 30, 35, 40, 45, 50, 60]
}

df = pd.DataFrame(data)

# Input and Output
X = df[["Area"]]
y = df["Price"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy metrics
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)

print("Actual Values:", list(y_test))
print("Predicted Values:", y_pred)

print("MAE:", mae)
print("MSE:", mse)

# Predict new house price
new_price = model.predict([[2700]])
print("Predicted Price for 2700 sqft:", new_price[0], "Lakhs")