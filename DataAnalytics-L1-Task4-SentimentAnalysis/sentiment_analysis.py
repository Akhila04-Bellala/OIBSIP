
import os
import re
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix
)
from wordcloud import WordCloud

# Create folder for results
os.makedirs("results", exist_ok=True)

# 1. Load dataset
df = pd.read_csv("sentiment.csv")

print("Original dataset shape:", df.shape)
print("\nMissing values:\n", df[["sentence", "label"]].isnull().sum())

df = df.dropna(subset=["sentence", "label"])
df["label"] = df["label"].astype(str).str.lower().str.strip()

print("\nSentiment distribution:\n", df["label"].value_counts())

# 2. Visualise sentiment distribution
df["label"].value_counts().reindex(
    ["positive", "negative", "neutral"]
).plot(kind="bar", title="Sentiment Distribution")

plt.xlabel("Sentiment")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.savefig("results/sentiment_distribution.png")
plt.close()

# 3. Text preprocessing
stemmer = PorterStemmer()
stop_words = set(ENGLISH_STOP_WORDS)

def clean_text(text):
    text = str(text).lower()
    tokens = re.findall(r"\b[a-z]+\b", text)
    tokens = [
        stemmer.stem(word)
        for word in tokens
        if word not in stop_words
    ]
    return " ".join(tokens)

# Use a 30,000-row sample to reduce training time
if len(df) > 30000:
    df = df.sample(n=30000, random_state=42)

df["clean_text"] = df["sentence"].apply(clean_text)
df = df[df["clean_text"].str.strip() != ""]

# 4. Word clouds for each sentiment
for sentiment in ["positive", "negative", "neutral"]:
    words = " ".join(
        df.loc[df["label"] == sentiment, "clean_text"]
    )

    if words.strip():
        cloud = WordCloud(
            width=800,
            height=400,
            background_color="white"
        ).generate(words)

        cloud.to_file(f"results/{sentiment}_wordcloud.png")

# 5. TF-IDF feature extraction
# TF-IDF converts text into numerical features.
# It gives importance to useful words and reduces the weight
# of words that occur very frequently.

X = df["clean_text"]
y = df["label"]

vectorizer = TfidfVectorizer(max_features=8000, ngram_range=(1, 2))
X_tfidf = vectorizer.fit_transform(X)

# 6. Split data into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 7. Train two classification models
models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=300)
}

results = []
best_accuracy = -1
best_predictions = None
best_model_name = ""

for name, model in models.items():
    print(f"\n========== {name} ==========")

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("\nClassification Report:\n")
    print(classification_report(y_test, predictions, zero_division=0))

    results.append({
        "Model": name,
        "Accuracy": accuracy
    })

    # 8. Confusion matrix for each model
    labels = ["negative", "neutral", "positive"]
    matrix = confusion_matrix(y_test, predictions, labels=labels)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels
    )
    plt.title(f"{name} Confusion Matrix")
    plt.xlabel("Predicted Sentiment")
    plt.ylabel("Actual Sentiment")
    plt.tight_layout()
    plt.savefig(f"results/{name.lower().replace(' ', '_')}_confusion_matrix.png")
    plt.close()

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_predictions = predictions
        best_model_name = name

# 9. Compare model performance
comparison = pd.DataFrame(results)
comparison.to_csv("results/model_comparison.csv", index=False)

print("\nModel Comparison:\n", comparison)
print("\nBest Model:", best_model_name)

# 10. Error analysis: five misclassified examples
error_data = pd.DataFrame({
    "Actual": y_test.reset_index(drop=True),
    "Predicted": best_predictions,
    "Text": df.loc[y_test.index, "sentence"].reset_index(drop=True)
})

errors = error_data[
    error_data["Actual"] != error_data["Predicted"]
].head(5)

errors.to_csv("results/misclassified_examples.csv", index=False)

print("\nFive Misclassified Examples:\n")
print(errors.to_string(index=False))

print("\nAnalysis completed successfully!")
print("Check the results folder for charts and output files.")
