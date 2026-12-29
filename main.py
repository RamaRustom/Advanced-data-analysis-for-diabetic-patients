import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")

df = pd.read_csv("Diabetes_csv/diabetes.csv")

print("\nFirst five rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns)

print("\nDataset information:")
df.info()

print("\nDescriptive statistics:")
print(df.describe())

# التحقق من القيم المفقودة

print("\nMissing values:")
print(df.isnull().sum())

# التحقق من الصفوف المكررة

print("\nDuplicate rows:")
print(df.duplicated().sum())

# فحص القيم الصفرية في الأعمدة الطبية

zero_columns = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

print("\nZero values:")
print((df[zero_columns] == 0).sum())

data = df.copy()

data[zero_columns] = data[zero_columns].replace(0, np.nan)

print("\nMissing values after processing:")
print(data.isnull().sum())

outcome_counts = df["Outcome"].value_counts().sort_index()

print("\nOutcome counts:")
print(outcome_counts)

outcome_percentages = (
    df["Outcome"].value_counts(normalize=True).sort_index() * 100
)

print("\nOutcome percentages:")
print(outcome_percentages)

print(
    "\nOutcome 1 percentage:",
    round(outcome_percentages.get(1, 0), 2),
    "%"
)


plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="Outcome")

plt.title("Diabetes Outcome Distribution")
plt.xlabel("Outcome")
plt.ylabel("Number of People")

plt.show()

df["GlucoseGroup"] = pd.qcut(
    df["Glucose"],
    q=4,
    duplicates="drop"
)

glucose_summary = (
    df.groupby("GlucoseGroup", observed=False)["Outcome"]
    .agg(["count", "mean"])
)

glucose_summary["Percentage"] = glucose_summary["mean"] * 100

print("\nGlucose analysis:")
print(glucose_summary)

plt.figure(figsize=(9, 5))

sns.barplot(
    data=df,
    x="GlucoseGroup",
    y="Outcome",
    errorbar=None
)

plt.title("Diabetes Outcome by Glucose Level")
plt.xlabel("Glucose Groups")
plt.ylabel("Outcome Rate")

plt.xticks(rotation=20)

plt.show()

plt.figure(figsize=(7, 5))

sns.boxplot(
    data=data,
    x="Outcome",
    y="Glucose"
)

plt.title("Glucose Level by Outcome")
plt.xlabel("Outcome")
plt.ylabel("Glucose")

plt.show()

data["AgeGroup"] = pd.cut(
    data["Age"],
    bins=[20, 30, 40, 50, 60, 100],
    labels=["21-30", "31-40", "41-50", "51-60", "61+"]
)

age_summary = (
    data.groupby("AgeGroup", observed=False)["Outcome"]
    .agg(["count", "mean"])
)

age_summary["Percentage"] = age_summary["mean"] * 100

print("\nAge analysis:")
print(age_summary)

plt.figure(figsize=(8, 5))

sns.barplot(
    data=data,
    x="AgeGroup",
    y="Outcome",
    errorbar=None
)

plt.title("Diabetes Outcome by Age Group")
plt.xlabel("Age Group")
plt.ylabel("Outcome Rate")

plt.show()

data["BMIGroup"] = pd.qcut(
    data["BMI"],
    q=4,
    duplicates="drop"
)

bmi_summary = (
    data.groupby("BMIGroup", observed=False)["Outcome"]
    .agg(["count", "mean"])
)

bmi_summary["Percentage"] = bmi_summary["mean"] * 100

print("\nBMI analysis:")
print(bmi_summary)

plt.figure(figsize=(9, 5))

sns.barplot(
    data=data,
    x="BMIGroup",
    y="Outcome",
    errorbar=None
)

plt.title("Diabetes Outcome by BMI")
plt.xlabel("BMI Groups")
plt.ylabel("Outcome Rate")

plt.xticks(rotation=20)

plt.show()

plt.figure(figsize=(7, 5))

sns.boxplot(
    data=data,
    x="Outcome",
    y="BMI"
)

plt.title("BMI by Outcome")
plt.xlabel("Outcome")
plt.ylabel("BMI")

plt.show()

numeric_columns = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    "Outcome"
]

correlation = data[numeric_columns].corr()

print("\nCorrelation matrix:")
print(correlation)

plt.figure(figsize=(11, 8))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    center=0
)

plt.title("Correlation Heatmap")

plt.show()

group_comparison = (
    data.groupby("Outcome")[numeric_columns[:-1]]
    .agg(["count", "mean", "median"])
    .round(2)
)

print("\nGroup comparison:")
print(group_comparison)

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

sns.boxplot(
    data=data,
    x="Outcome",
    y="Glucose",
    ax=axes[0]
)

axes[0].set_title("Glucose")

sns.boxplot(
    data=data,
    x="Outcome",
    y="BMI",
    ax=axes[1]
)

axes[1].set_title("BMI")

sns.boxplot(
    data=data,
    x="Outcome",
    y="Age",
    ax=axes[2]
)

axes[2].set_title("Age")

plt.tight_layout()

plt.show()

print("\n===================================")
print("FINAL PROJECT RESULTS")
print("===================================")

print("\nTotal records:")
print(len(df))

print("\nOutcome 1 cases:")
print(int(df["Outcome"].sum()))

print("\nOutcome 1 percentage:")
print(round(df["Outcome"].mean() * 100, 2), "%")

print("\nGlucose results:")
print(glucose_summary[["count", "Percentage"]].round(2))

print("\nAge results:")
print(age_summary[["count", "Percentage"]].round(2))

print("\nBMI results:")
print(bmi_summary[["count", "Percentage"]].round(2))

data.to_csv(
    "diabetes_clean_data.csv",
    index=False
)

print("\nCleaned data saved successfully")

print("\nProject completed successfully")