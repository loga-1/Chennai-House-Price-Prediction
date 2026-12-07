import pandas as pd

# Load Dataset
df = pd.read_csv("dataset/chennai_house_price_sample.csv")

# Display First 5 Rows
print(df.head())


# Dataset Shape
print("\nDataset Shape:")
print(df.shape)

# Dataset Information
print("\nDataset Information:")
df.info()

# Statistical Summary
print("\nStatistical Summary:")
print(df.describe())



# Missing Values Check
print("\nMissing Values:")
print(df.isnull().sum())

# Duplicate Check
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# Dataset Columns
print("\nColumn Names:")
print(df.columns)


# Unique Locations
print("\nAvailable Locations:")
print(df["Location"].unique())

# Property Types
print("\nProperty Types:")
print(df["Property_Type"].unique())

# Number of Houses in Each Location
print("\nHouse Count by Location:")
print(df["Location"].value_counts())

import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(10, 5))

sns.countplot(
    data=df,
    x="Location",
    order=df["Location"].value_counts().index
)

plt.title("Number of Houses in Each Location")
plt.xlabel("Location")
plt.ylabel("House Count")
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()


plt.figure(figsize=(10, 5))

sns.scatterplot(
    data=df,
    x="Area_Sqft",
    y="Price_INR",
    hue="Property_Type"
)

plt.title("House Area vs House Price")
plt.xlabel("Area (Square Feet)")
plt.ylabel("Price (INR)")

plt.show()


plt.figure(figsize=(7, 7))

df["Property_Type"].value_counts().plot(
    kind="pie",
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Property Type Distribution")
plt.ylabel("")

plt.show()

# Correlation Heatmap

plt.figure(figsize=(10, 6))

numeric_df = df.select_dtypes(include="number")

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Feature Correlation Heatmap")
plt.show()