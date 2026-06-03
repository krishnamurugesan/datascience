import pandas as pd
data = {
    "Name": ["Ram", "Sam", None, "John"],
    "Marks": [90, None, 85, 95],
    "City": ["Chennai", "Salem", None, "Madurai"]
}
df = pd.DataFrame(data)
print(df)
print("Original Dataset:\n")
print(df)
print("\nMissing Values Count:\n")
print(df.isnull().sum())
df["Marks"] = df["Marks"].fillna(df["Marks"].mean())

df["City"] = df["City"].fillna("Unknown")

df["Name"] = df["Name"].fillna("No Name")
print("\nFinal Dataset After Preprocessing:\n")
print(df)


