
# Sentiment Analysis – OIBSIP Level 1 Task 4

## Project Overview
This project uses Machine Learning and Natural Language Processing (NLP) to classify text into three sentiment categories: Positive, Negative, and Neutral.

## Objective
To analyse text data and identify public opinion using sentiment classification models.

## Tools and Technologies
- Python 3.13
- Pandas
- Scikit-learn
- NLTK
- Matplotlib
- Seaborn
- WordCloud
- VS Code

## Dataset
Dataset: Sentiment Merged Dataset  
Source: https://huggingface.co/datasets/jbeno/sentiment_merged

- Original records: 102,097
- Missing values in sentence and label: 0
- Sentiment categories: Positive, Negative, Neutral

A random sample of 30,000 records was used for model training and evaluation.

## Data Preprocessing
- Converted text to lowercase.
- Removed punctuation and special characters.
- Tokenised text into words.
- Removed English stopwords.
- Applied stemming using Porter Stemmer.

## Feature Extraction
TF-IDF (Term Frequency–Inverse Document Frequency) converts text into numerical features. It gives importance to useful words and reduces the weight of very common words.

## Machine Learning Models
1. Multinomial Naive Bayes
2. Logistic Regression

The dataset was split into 80% training data and 20% testing data.

## Model Results

| Model | Accuracy |
|---|---:|
| Naive Bayes | 61.68% |
| Logistic Regression | 63.02% |

Best-performing model: Logistic Regression.

## Visualisations
- Sentiment distribution chart
- Positive sentiment word cloud
- Negative sentiment word cloud
- Neutral sentiment word cloud
- Confusion matrices for both models

## Error Analysis
Five misclassified examples were saved in `results/misclassified_examples.csv`.

Some errors may occur because text can contain mixed opinions, sarcasm, context-dependent expressions, or unclear wording.

## Conclusion
Logistic Regression achieved the highest accuracy of 63.02% among the two tested models. This project demonstrates how sentiment analysis can help businesses understand customer feedback, product reviews, and public opinion.

## Author
Akhila Bellala
