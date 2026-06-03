import joblib

model = joblib.load("salary_model.pkl")

result = model.predict([[6]])

print(result)