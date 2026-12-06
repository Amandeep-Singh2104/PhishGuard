
import pandas as pd
import joblib

from pathlib import Path
from scipy.io import arff

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load dataset
data, metadata = arff.loadarff(
    "dataset/Training Dataset.arff"
)

df = pd.DataFrame(data)

# Convert byte values if required
for column in df.select_dtypes(include=["object"]).columns:
    df[column] = df[column].apply(
        lambda x: x.decode("utf-8")
        if isinstance(x, bytes) else x
    )

# Separate features and target
X = df.drop("Result", axis=1)
y = df["Result"].astype(int)

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)

# Train model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Phishing", "Legitimate"]
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save trained model
Path("models").mkdir(exist_ok=True)

joblib.dump(model, "models/phishing_model.pkl")

print("\nModel saved successfully!")
