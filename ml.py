import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Dataset
data = {
    "Hours_Studied": [1, 2, 3, 4, 5, 6, 7, 8],
    "Pass": [0, 0, 0, 1, 1, 1, 1, 1]
}

# Create DataFrame
df = pd.DataFrame(data)

print("----- DATASET -----")
print(df)

# Input and Output
X = df[["Hours_Studied"]]
y = df["Pass"]

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Machine Learning Model
model = LogisticRegression()

# Train Model
model.fit(X_train, y_train)

# User Input
hours = int(input("Enter study hours: "))

# Prediction
prediction = model.predict([[hours]])

# Output
if prediction[0] == 1:
    print("Student Will PASS")
else:
    print("Student Will FAIL")