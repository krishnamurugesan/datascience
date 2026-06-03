import pandas as pd
from sklearn.preprocessing import StandardScaler

data = {
    "gold price": [1000, 2000, 2500, 4000, 8000]
}

df = pd.DataFrame(data)

print("----- ORIGINAL DATA -----")
print(df)

scaler = StandardScaler()

df["Scaled_Data"] = scaler.fit_transform(df[["gold price"]])

print("\n----- AFTER STANDARD SCALER -----")
print(df)
