from scipy.stats import chi2_contingency, ttest_ind
import pandas as pd


def run_tests(df):
# Chi-square: Sex vs Survival
  table = pd.crosstab(df['Sex'], df['Survived'])
chi2, p, _, _ = chi2_contingency(table)
print("Chi-square test (Sex vs Survival): p-value =", p)


# t-test: Age difference
  survived = df[df['Survived']==1]['Age'].dropna()
not_survived = df[df['Survived']==0]['Age'].dropna()
t, p = ttest_ind(survived, not_survived)
print("T-test (Age vs Survival): p-value =", p)