
import re
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter, defaultdict
from difflib import get_close_matches
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# 1. Load and preprocess corpus
with open("corpus.txt", "r", encoding="utf-8") as file:
    text = file.read().lower()

words = re.findall(r"\b[a-z]+\b", text)

stopwords = {
    "the", "a", "an", "and", "or", "is", "are", "was", "were",
    "to", "of", "in", "on", "for", "with", "it", "that", "this",
    "as", "at", "by", "be", "i", "you", "he", "she", "they",
    "we", "his", "her", "them", "my", "me", "not", "but"
}

words = [word for word in words if word not in stopwords and len(word) > 1]

print("Total processed words:", len(words))

# 2. Word frequency
word_counts = Counter(words)

# 3. Build bigram and trigram autocomplete models
bigrams = defaultdict(Counter)
trigrams = defaultdict(Counter)

for i in range(len(words) - 1):
    bigrams[words[i]][words[i + 1]] += 1

for i in range(len(words) - 2):
    trigrams[(words[i], words[i + 1])][words[i + 2]] += 1

def bigram_predict(prefix):
    return [word for word, count in bigrams[prefix].most_common(3)]

def trigram_predict(prefix):
    parts = prefix.lower().split()
    if len(parts) < 2:
        return []
    return [word for word, count in trigrams[(parts[-2], parts[-1])].most_common(3)]

# 4. Test autocomplete on 10 prefixes
test_prefixes = list(bigrams.keys())[:10]

print("\n========== AUTOCOMPLETE RESULTS ==========")

for prefix in test_prefixes:
    print("\nPrefix:", prefix)
    print("Bigram predictions:", bigram_predict(prefix))
    print("Trigram predictions:", trigram_predict(" ".join(words[words.index(prefix):words.index(prefix)+2])))

# 5. Autocorrect using two approaches
vocabulary = set(words)

def spell_correct(word):
    matches = get_close_matches(word, vocabulary, n=1, cutoff=0.75)
    return matches[0] if matches else word

def levenshtein(a, b):
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        current = [i]
        for j, char_b in enumerate(b, 1):
            insert = current[j - 1] + 1
            delete = previous[j] + 1
            replace = previous[j - 1] + (char_a != char_b)
            current.append(min(insert, delete, replace))
        previous = current
    return previous[-1]

def edit_distance_correct(word):
    candidates = [w for w in vocabulary if abs(len(w) - len(word)) <= 2]
    if not candidates:
        return word
    return min(candidates, key=lambda w: levenshtein(word, w))

misspelled = [
    "appl", "frend", "watre", "hous", "beutiful",
    "becaus", "thier", "recieve", "famly", "littel",
    "hapy", "writting", "goverment", "enviroment",
    "studing", "langauge", "pepole", "wierd",
    "acheive", "adress"
]

expected = [
    "apple", "friend", "water", "house", "beautiful",
    "because", "their", "receive", "family", "little",
    "happy", "writing", "government", "environment",
    "studying", "language", "people", "weird",
    "achieve", "address"
]

spell_predictions = []
edit_predictions = []

print("\n========== AUTOCORRECT RESULTS ==========")

for wrong, correct in zip(misspelled, expected):
    spell_result = spell_correct(wrong)
    edit_result = edit_distance_correct(wrong)

    spell_predictions.append(spell_result)
    edit_predictions.append(edit_result)

    print(
        wrong, "| Expected:", correct,
        "| Spell correction:", spell_result,
        "| Edit-distance:", edit_result
    )

spell_accuracy = sum(
    p == e for p, e in zip(spell_predictions, expected)
) / len(expected) * 100

edit_accuracy = sum(
    p == e for p, e in zip(edit_predictions, expected)
) / len(expected) * 100

print("\nSpell correction accuracy:", round(spell_accuracy, 2), "%")
print("Edit-distance accuracy:", round(edit_accuracy, 2), "%")

# 6. Precision and recall for autocorrect
def calculate_metrics(predictions):
    tp = sum(p == e for p, e in zip(predictions, expected))
    fp = len(predictions) - tp
    fn = len(expected) - tp
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    return precision, recall

print("\nSpell correction precision and recall:", calculate_metrics(spell_predictions))
print("Edit-distance precision and recall:", calculate_metrics(edit_predictions))

# 7. Autocomplete evaluation using known next words
hits = 0
suggestion_count = 0

for i in range(len(words) - 1):
    prefix = words[i]
    actual = words[i + 1]
    predictions = bigram_predict(prefix)
    suggestion_count += len(predictions)
    if actual in predictions:
        hits += 1

autocomplete_precision = hits / suggestion_count if suggestion_count else 0
autocomplete_recall = hits / (len(words) - 1)

print("\nAutocomplete precision@3:", round(autocomplete_precision, 4))
print("Autocomplete recall@3:", round(autocomplete_recall, 4))

# 8. Top 20 frequent words chart
top_words = word_counts.most_common(20)
labels, counts = zip(*top_words)

plt.figure(figsize=(12, 6))
plt.bar(labels, counts)
plt.xticks(rotation=45)
plt.title("Top 20 Most Frequent Words")
plt.xlabel("Words")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("top_20_words.png")
plt.show()

# 9. Autocorrect confusion matrix
actual_labels = [1] * len(expected)
predicted_labels = [int(p == e) for p, e in zip(spell_predictions, expected)]

cm = confusion_matrix(actual_labels, predicted_labels, labels=[0, 1])
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Incorrect", "Correct"]
)
display.plot()
plt.title("Autocorrect Results - Spell Correction")
plt.tight_layout()
plt.savefig("autocorrect_confusion_matrix.png")
plt.show()

# 10. Save comparison results
comparison = pd.DataFrame({
    "Method": ["Spell Correction", "Edit Distance"],
    "Accuracy (%)": [spell_accuracy, edit_accuracy]
})
comparison.to_csv("autocorrect_comparison.csv", index=False)

print("\nProject completed. Output files saved.")
