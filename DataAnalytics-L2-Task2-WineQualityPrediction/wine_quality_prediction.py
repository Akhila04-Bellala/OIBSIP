import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("winequality-red.csv", sep=";")

# Dataset overview
print("Dataset Shape:", df.shape)

print("\nFirst 5 Rows:")
print(df.head())

print("\nColumn Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:", df.duplicated().sum())

print("\nWine Quality Distribution:")
print(df["quality"].value_counts().sort_index())

print("\nStatistical Summary:")
print(df.describe())
# Remove duplicate records
df = df.drop_duplicates()

print("\nAfter Removing Duplicates:")
print("New Dataset Shape:", df.shape)
print("Remaining Duplicates:", df.duplicated().sum())
# Create Results folder
import os
os.makedirs("Results", exist_ok=True)

# 1. Wine Quality Distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="quality")
plt.title("Wine Quality Distribution")
plt.xlabel("Quality Score")
plt.ylabel("Number of Wines")
plt.savefig("Results/quality_distribution.png")
plt.show()

# 2. Feature Distribution
df.hist(figsize=(15, 12), bins=20)
plt.suptitle("Distribution of Wine Chemical Features")
plt.tight_layout()
plt.savefig("Results/feature_distribution.png")
plt.show()

# 3. Correlation Heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Wine Quality Correlation Heatmap")
plt.tight_layout()
plt.savefig("Results/correlation_heatmap.png")
plt.show()

print("\nVisualizations saved successfully in Results folder.")

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report

# Separate features and target
X = df.drop("quality", axis=1)
y = df["quality"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Define models
models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=200, random_state=42
    ),
    "SGD Classifier": make_pipeline(
        StandardScaler(),
        SGDClassifier(max_iter=2000, random_state=42)
    ),
    "SVC": make_pipeline(
        StandardScaler(),
        SVC()
    )
}

# Train and evaluate models
results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    results.append({"Model": name, "Accuracy": accuracy})

    print(f"\n========== {name} ==========")
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print(classification_report(y_test, predictions, zero_division=0))

# Save model comparison
comparison = pd.DataFrame(results)
comparison.to_csv("Results/model_comparison.csv", index=False)

print("\nModel Comparison:")
print(comparison)
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Generate confusion matrices
for name, model in models.items():
    predictions = model.predict(X_test)

    cm = confusion_matrix(y_test, predictions)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=model.classes_ if name == "Random Forest"
        else model[-1].classes_
    )

    display.plot(cmap="Blues", xticks_rotation=45)
    plt.title(f"{name} Confusion Matrix")
    plt.tight_layout()

    filename = name.lower().replace(" ", "_")
    plt.savefig(f"Results/{filename}_confusion_matrix.png")
    plt.show()

print("Confusion matrices saved successfully.")
# Random Forest Feature Importance
rf_model = models["Random Forest"]

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf_model.feature_importances_
})

importance = importance.sort_values(
    by="Importance", ascending=False
)

print("\nRandom Forest Feature Importance:")
print(importance)

plt.figure(figsize=(10, 6))
sns.barplot(data=importance, x="Importance", y="Feature")
plt.title("Random Forest Feature Importance")
plt.tight_layout()
plt.savefig("Results/feature_importance.png")
plt.show()

importance.to_csv("Results/feature_importance.csv", index=False)

print("Feature importance saved successfully.")