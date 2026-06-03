import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
data = {
    "Salary": [15000, 20000, None, 30000, 40000, 50000, None, 70000],
    "Buy_Laptop": [0, 0, 0, 1, 1, 1, 1, 1]
}
df = pd.DataFrame(data)

print("Original Data")
print(df)

print("Null Values")
print(df.isnull())

df["Salary"] = df["Salary"].fillna(df["Salary"].mean())

print("After fillna")
print(df)

X = df[["Salary"]]
y = df["Buy_Laptop"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = LogisticRegression()
model.fit(X_train, y_train)
result = model.predict([[18000]])
print("\nPrediction:", result)