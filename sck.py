import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Real-world data
data = {
    "Experience": [1, 2, 3, 4, 5, 6, 7, 8],
    "Salary": [25000, 30000, 35000, 45000, 50000, 60000, 65000, 70000]
}

df = pd.DataFrame(data)

X = df[["Experience"]]
y = df["Salary"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

print("Training Data")
print(X_train)

print("\nTesting Data")
print(X_test)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict salary for test data
predictions = model.predict(X_test)

print("\nPredicted Salaries")
print(predictions)