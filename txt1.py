import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Load the Adult dataset
df = pd.read_csv("adult.csv")

# Display basic information
print("Dataset Shape:", df.shape)
print("\nFirst 5 Rows:")
print(df.head())

# Check for missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Create LabelEncoder object
le = LabelEncoder()

# Encode all categorical columns
for col in df.columns:
    if df[col].dtype == "object":
        df[col] = le.fit_transform(df[col].astype(str))

# Define features and target
X = df.drop("income", axis=1)   # Replace 'income' if your target column has a different name
y = df["income"]

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Display results
print("\nTraining Features Shape:", X_train.shape)
print("Testing Features Shape:", X_test.shape)
print("Training Target Shape:", y_train.shape)
print("Testing Target Shape:", y_test.shape)

# Show sample records
print("\nSample Training Data:")
print(X_train.head())

print("\nSample Testing Data:")
print(X_test.head())