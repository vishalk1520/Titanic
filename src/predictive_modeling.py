# ==========================
# Titanic Survival Prediction
# ==========================

# 1. Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 2. Load dataset
df = pd.read_csv("train.csv")       # <-- replace with your path if needed
print("First 5 rows of data:\n", df.head(), "\n")

# 3. Clean / preprocess
df = df.drop(columns=["PassengerId", "Name", "Ticket", "Cabin"])

df["Age"].fillna(df["Age"].median(), inplace=True)
df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)

# Encode categorical variables
le = LabelEncoder()
for col in ["Sex", "Embarked"]:
    df[col] = le.fit_transform(df[col])

print("Missing values after cleaning:\n", df.isna().sum(), "\n")

# 4. Split into features and target
X = df.drop("Survived", axis=1)
y = df["Survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Build & train model
model = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)
model.fit(X_train, y_train)

# 6. Evaluate model
y_pred = model.predict(X_test)

print("Accuracy: {:.2f}%".format(accuracy_score(y_test, y_pred) * 100))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# 7. Predict for a sample passenger
sample = pd.DataFrame([{
    "Pclass": 3,
    "Sex": 0,        # 0=female, 1=male (depends on encoding above)
    "Age": 25,
    "SibSp": 0,
    "Parch": 0,
    "Fare": 7.25,
    "Embarked": 2    # (0=C,1=Q,2=S — check your mapping)
}])

print("\nSample passenger survival prediction:", model.predict(sample))
