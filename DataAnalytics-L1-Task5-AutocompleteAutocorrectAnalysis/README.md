
# Autocomplete and Autocorrect Data Analytics

## Project Overview
This project analyses autocomplete and autocorrect techniques using Natural Language Processing (NLP) and Python.

## Objectives
- Build a frequency-based autocomplete system.
- Implement bigram and trigram prediction models.
- Develop autocorrect using similarity matching and edit distance.
- Evaluate prediction and correction performance.
- Compare different approaches using metrics and visualisations.

## Dataset
- Text corpus: Alice's Adventures in Wonderland.
- Source: Project Gutenberg.
- Preprocessed words: 18,222.

## Technologies Used
- Python
- Pandas
- NLTK
- Matplotlib
- Scikit-learn
- Regular Expressions

## Methods
### Autocomplete
- Bigram model
- Trigram model

### Autocorrect
- Similarity matching using difflib
- Custom Levenshtein edit distance

## Results
- Spell correction accuracy: 65%
- Edit-distance accuracy: 60%
- Autocomplete precision@3: 16.33%
- Autocomplete recall@3: 44.95%

## Visualisations
- Top 20 frequent words
- Autocorrect confusion matrix
- Autocorrect method comparison

## Limitations
The models use a single-book corpus, so their vocabulary and predictions are limited. They do not have the context awareness or large vocabulary of modern keyboard applications.

## Conclusion
The project demonstrates basic autocomplete and autocorrect techniques and compares their performance using Python.

## Author
Akhila Bellala
