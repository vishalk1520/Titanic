import pandas as pd


# Load Titanic dataset
def load_data():
 df = pd.read_csv("data/titanic.csv")
 print(df.info())
 print(df.head())

 return df