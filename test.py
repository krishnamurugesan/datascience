from sklearn.linear_model import LinearRegression
import joblib

# Sample data
X = [[1], [2], [3], [4], [5]]
y = [10, 20, 30, 40, 50]

# Train model
model = LinearRegression()
model.fit(X, y)

# Save model
joblib.dump(model, "salary_model.pkl")
print("Model Saved Successfully!")