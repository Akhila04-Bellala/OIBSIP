# Wine Quality Prediction

## 1. Project Overview
This project uses machine learning classification algorithms to predict the quality of red wine based on its physicochemical properties.

## 2. Objective
- Analyse the red wine quality dataset.
- Perform data cleaning and exploratory data analysis.
- Train and compare three classification models.
- Identify the best-performing model.

## 3. Dataset Description
- **Dataset:** Red Wine Quality Dataset (UCI Machine Learning Repository)
- **Original Records:** 1,599
- **Records After Cleaning:** 1,359
- **Total Columns:** 12
- **Input Features:** 11
- **Target Variable:** Quality

### Input Features
Fixed acidity, volatile acidity, citric acid, residual sugar, chlorides, free sulfur dioxide, total sulfur dioxide, density, pH, sulphates and alcohol.

## 4. Data Preprocessing
- Loaded the dataset using Pandas.
- Checked missing values.
- Identified and removed 240 duplicate records.
- Separated input features and target variable.
- Split the dataset into training and testing sets using stratification.
- Applied feature scaling for SGD and SVC models.

## 5. Exploratory Data Analysis
The following visualizations were created:
- Wine Quality Distribution
- Chemical Feature Distribution
- Correlation Heatmap

## 6. Machine Learning Models
Three classification algorithms were implemented:
1. Random Forest Classifier
2. SGD Classifier
3. Support Vector Classifier (SVC)

## 7. Model Evaluation

| Model | Accuracy |
|---|---:|
| Random Forest | 61.40% |
| SGD Classifier | 45.59% |
| SVC | 59.19% |

**Best Performing Model:** Random Forest Classifier with 61.40% accuracy.

Evaluation was performed using accuracy and classification reports. Confusion matrices were also generated for all three models.

## 8. Feature Importance
Random Forest feature importance was calculated and visualized to identify the chemical properties that contributed most to predictions.

## 9. Project Structure

```text
Wine_Quality_Prediction/
│
├── wine_quality_prediction.py
├── winequality-red.csv
├── README.md
│
└── Results/
    ├── quality_distribution.png
    ├── feature_distribution.png
    ├── correlation_heatmap.png
    ├── model_comparison.csv
    ├── random_forest_confusion_matrix.png
    ├── sgd_classifier_confusion_matrix.png
    ├── svc_confusion_matrix.png
    ├── feature_importance.png
    └── feature_importance.csv
```

## 10. Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- VS Code

## 11. Conclusion
The project successfully trained and compared three machine learning classification algorithms. Random Forest achieved the highest accuracy of 61.40%, followed by SVC at 59.19% and SGD Classifier at 45.59%.

The dataset contains imbalanced quality classes, which makes predicting less common quality scores more challenging.

## 12. Author
**Akhila Bellala**

Oasis Infobyte (OIBSIP) – Data Analytics Internship
