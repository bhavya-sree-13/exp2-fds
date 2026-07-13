import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("Automobile_data.csv")

# Display dataset
print("First 5 rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns)

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Description:")
print(df.describe())


# -----------------------------
# DATA VISUALIZATION
# -----------------------------

# 1. Missing Values Graph
plt.figure(figsize=(10,5))
df.isnull().sum().plot(kind='bar')
plt.title("Missing Values in Automobile Dataset")
plt.xlabel("Columns")
plt.ylabel("Count")
plt.xticks(rotation=90)
plt.show()


# 2. Correlation Heatmap
plt.figure(figsize=(12,8))

numeric_df = df.select_dtypes(include=['number'])

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")
plt.show()


# 3. Price Distribution
if 'price' in df.columns:
    plt.figure(figsize=(8,5))
    sns.histplot(df['price'], kde=True)
    plt.title("Car Price Distribution")
    plt.xlabel("Price")
    plt.show()


# 4. Horsepower Distribution
if 'horsepower' in df.columns:
    plt.figure(figsize=(8,5))
    sns.histplot(df['horsepower'], kde=True)
    plt.title("Horsepower Distribution")
    plt.xlabel("Horsepower")
    plt.show()


# 5. Engine Size vs Price
if 'engine-size' in df.columns and 'price' in df.columns:
    plt.figure(figsize=(8,5))
    sns.scatterplot(
        data=df,
        x='engine-size',
        y='price'
    )
    plt.title("Engine Size vs Price")
    plt.show()


# 6. Car Body Type Count
if 'body-style' in df.columns:
    plt.figure(figsize=(8,5))
    sns.countplot(
        data=df,
        x='body-style'
    )
    plt.title("Number of Cars by Body Style")
    plt.xticks(rotation=45)
    plt.show()


# 7. Fuel Type Count
if 'fuel-type' in df.columns:
    plt.figure(figsize=(8,5))
    sns.countplot(
        data=df,
        x='fuel-type'
    )
    plt.title("Fuel Type Distribution")
    plt.show()


# 8. Drive Wheels Count
if 'drive-wheels' in df.columns:
    plt.figure(figsize=(8,5))
    sns.countplot(
        data=df,
        x='drive-wheels'
    )
    plt.title("Drive Wheel Distribution")
    plt.show()


# 9. Pair Plot
sns.pairplot(
    numeric_df
)
plt.show()


print("Analysis Completed Successfully!")