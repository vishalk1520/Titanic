import statsmodels.formula.api as smf


def build_model(df):
  model = smf.logit("Survived ~ C(Sex) + C(Pclass) + Age + Fare", data=df).fit()
  print(model.summary())
  