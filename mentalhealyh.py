import joblib
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load dataset

df = pd.read_csv("Teen_Mental_Health_Dataset.csv")
df = df.dropna()

# Encode categorical columns
gender_le = LabelEncoder()
platform_le = LabelEncoder()
target_le = LabelEncoder()

df["gender"] = gender_le.fit_transform(df["gender"])
df["platform_usage"] = platform_le.fit_transform(df["platform_usage"])
df["social_interaction_level"] = target_le.fit_transform(df["social_interaction_level"])

# Features
X = df[[
    "age","gender","daily_social_media_hours","platform_usage",
    "sleep_hours","screen_time_before_sleep","academic_performance",
    "physical_activity","stress_level","anxiety_level","addiction_level","depression_label"
]]

y = df["social_interaction_level"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=10, random_state=42
)
print(X_test)
# Train model
# Train model

model = RandomForestClassifier(
    n_estimators=500,
    max_depth=20,
    min_samples_split=2,
    random_state=42
)
model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", round(accuracy * 100, 2), "%")
if accuracy >= 0.80:
    joblib.dump(model, "mental_health_model.pkl")
    print("Model Saved!")
else:
    print("Accuracy less than 80%, model not saved.")

# User Input
age = int(input("Age: "))

print("Gender values:", gender_le.classes_)
gender = input("Gender: ")

print("Platform values:", platform_le.classes_)
platform = input("Platform Usage: ")

daily_social_media_hours = float(input("Daily Social Media Hours: "))
sleep_hours = float(input("Sleep Hours: "))
screen_time_before_sleep = float(input("Screen Time Before Sleep: "))
academic_performance = float(input("Academic Performance: "))
physical_activity = float(input("Physical Activity: "))
stress_level = float(input("Stress Level: "))
anxiety_level = float(input("Anxiety Level: "))
addiction_level = float(input("Addiction Level: "))
depression_label = int(input("Depression Label (0 or 1): "))

# Encode inputs
gender = gender_le.transform([gender])[0]
platform = platform_le.transform([platform])[0]

# Predict
prediction = model.predict([[
    age,gender,daily_social_media_hours,platform,sleep_hours,screen_time_before_sleep,academic_performance,
    physical_activity,stress_level,anxiety_level,addiction_level,depression_label
]])

result = target_le.inverse_transform(prediction)

print("Predicted Social Interaction Level:", result[0])