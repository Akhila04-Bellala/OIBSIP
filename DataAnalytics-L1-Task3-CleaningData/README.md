
# OIBSIP Level 1 Task 3 – Data Cleaning

## Project Overview
This project demonstrates data cleaning using Python and Pandas on the Titanic dataset.

## Objective
To identify and handle missing values, duplicate records, inconsistent formatting, outliers, and incorrect data types to prepare a clean dataset for analysis.

## Tools and Technologies
- Python 3.13
- Pandas
- NumPy
- Visual Studio Code

## Dataset
Titanic Dataset – 891 original records.

## Data Cleaning Steps
1. Loaded the original Titanic dataset.
2. Generated an initial data quality report.
3. Identified and removed duplicate records.
4. Removed the deck column because it contained excessive missing values.
5. Filled missing Age and Fare values using the median.
6. Filled missing Embarked and Embark Town values using the mode.
7. Standardised text formatting.
8. Detected numerical outliers using the IQR method.
9. Corrected numerical data types.
10. Saved the cleaned dataset as titanic_cleaned.csv.

## Outlier Handling
Outliers were identified using the Interquartile Range (IQR) method. They were retained because extreme values may represent genuine passenger information.

## Output
- titanic_cleaned.csv – Cleaned dataset
- data_cleaning.py – Python cleaning script

## Result
After cleaning, the dataset contains 780 rows and 14 columns, with zero missing values and zero duplicate records.

## Conclusion
The project demonstrates a systematic data-cleaning process and produces a cleaned dataset ready for further analysis.
