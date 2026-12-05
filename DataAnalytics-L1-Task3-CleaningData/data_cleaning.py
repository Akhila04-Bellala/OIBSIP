
import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("titanic.csv")

print("========== INITIAL DATA REPORT ==========")
print("Original Shape:", df.shape)

# Initial data quality report
print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:", df.duplicated().sum())

print("\nData Types:")
print(df.dtypes)

print("\nNumerical Data Range:")
print(df.describe())

# Save before-cleaning details
before_rows = len(df)
before_missing = df.isnull().sum().sum()
before_duplicates = df.duplicated().sum()

# Remove duplicate records
df = df.drop_duplicates()

# Remove deck because most values are missing
if "deck" in df.columns:
    df = df.drop(columns=["deck"])
    print("\nRemoved deck column due to excessive missing values.")

# Handle missing numerical values
if "age" in df.columns:
    df["age"] = df["age"].fillna(df["age"].median())

if "fare" in df.columns:
    df["fare"] = df["fare"].fillna(df["fare"].median())

# Handle missing categorical values
for col in ["embarked", "embark_town"]:
    if col in df.columns:
        df[col] = df[col].fillna(df[col].mode()[0])

# Standardise text formatting
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()

if "sex" in df.columns:
    df["sex"] = df["sex"].str.lower().str.capitalize()

# Detect outliers using IQR
print("\n========== OUTLIER DETECTION ==========")

for col in ["age", "fare", "sibsp", "parch"]:
    if col in df.columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR

        outliers = ((df[col] < lower) | (df[col] > upper)).sum()
        print(f"{col}: {outliers} outliers detected and retained.")

# Correct data types
for col in ["survived", "pclass", "sibsp", "parch"]:
    if col in df.columns:
        df[col] = df[col].astype("int64")

for col in ["age", "fare"]:
    if col in df.columns:
        df[col] = df[col].astype("float64")
   # Final duplicate removal after all cleaning operations
df = df.drop_duplicates()     

# Final data quality report
print("\n========== BEFORE VS AFTER ==========")
print("Original Rows:", before_rows)
print("Final Rows:", len(df))
print("Duplicates Before:", before_duplicates)
print("Duplicates After:", df.duplicated().sum())
print("Missing Values Before:", before_missing)
print("Missing Values After:", df.isnull().sum().sum())

print("\nFinal Missing Values:")
print(df.isnull().sum())

print("\nFinal Data Types:")
print(df.dtypes)

# Save cleaned dataset
df.to_csv("titanic_cleaned.csv", index=False)

print("\nCleaned dataset saved as titanic_cleaned.csv")
print("Final Shape:", df.shape)

if "sex" in df.columns:
    df["sex"] = df["sex"].str.lower().str.capitalize()
    # Remove duplicates created after missing-value imputation
df = df.drop_duplicates()