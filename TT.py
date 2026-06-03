import pandas as pd
from sklearn.model_selection import train_test_split
data=[1,2,3,4,5]
df=pd.DataFrame(data)
print("-----original dat-----")
print(df)
train,test = train_test_split(
    data,
    test_size=0.2,
    random_state=42
)
print("train data=",train)
print("test data=",test)

