import seaborn as sns
import matplotlib.pyplot as plt


def explore_data(df):
  print(df.describe())
  print(df.groupby('Sex')['Survived'].mean())
  sns.countplot(x='Sex', hue='Survived', data=df)
plt.show()