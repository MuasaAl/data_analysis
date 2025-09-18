# Task 1: Load and Explore the Dataset
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# Load the Iris dataset
try:
    iris_raw = load_iris()
    iris_df = pd.DataFrame(data=iris_raw.data, columns=iris_raw.feature_names)
    iris_df['species'] = pd.Categorical.from_codes(iris_raw.target, iris_raw.target_names)
except Exception as e:
    print(f"Error loading dataset: {e}")

# Display first few rows
print("First 5 rows of the dataset:")
print(iris_df.head())

# Check data types and missing values
print("\nData types:")
print(iris_df.dtypes)

print("\nMissing values:")
print(iris_df.isnull().sum())

# Clean dataset (no missing values in Iris, but here's how you'd handle it)
iris_df.dropna(inplace=True)

# Task 2: Basic Data Analysis
print("\nBasic statistics:")
print(iris_df.describe())

# Group by species and compute mean of numerical columns
grouped_means = iris_df.groupby('species').mean()
print("\nMean values grouped by species:")
print(grouped_means)

# Observations
print("\nObservations:")
print("→ Setosa has the smallest petal measurements.")
print("→ Virginica tends to have the largest sepal and petal dimensions.")
print("→ Versicolor falls in between.")

# Task 3: Data Visualization
sns.set(style="whitegrid")

# Line Chart: Simulate time-series by plotting cumulative petal length
iris_df['index'] = range(len(iris_df))
iris_df['cumulative_petal_length'] = iris_df['petal length (cm)'].cumsum()

plt.figure(figsize=(10, 5))
sns.lineplot(x='index', y='cumulative_petal_length', data=iris_df)
plt.title('Cumulative Petal Length Over Samples')
plt.xlabel('Sample Index')
plt.ylabel('Cumulative Petal Length (cm)')
plt.show()

# Bar Chart: Average petal length per species
plt.figure(figsize=(8, 5))
sns.barplot(x=grouped_means.index, y=grouped_means['petal length (cm)'])
plt.title('Average Petal Length per Species')
plt.xlabel('Species')
plt.ylabel('Petal Length (cm)')
plt.show()

# Histogram: Distribution of sepal width
plt.figure(figsize=(8, 5))
sns.histplot(iris_df['sepal width (cm)'], bins=15, kde=True)
plt.title('Distribution of Sepal Width')
plt.xlabel('Sepal Width (cm)')
plt.ylabel('Frequency')
plt.show()

# Scatter Plot: Sepal length vs Petal length
plt.figure(figsize=(8, 5))
sns.scatterplot(x='sepal length (cm)', y='petal length (cm)', hue='species', data=iris_df)
plt.title('Sepal Length vs Petal Length')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.legend(title='Species')
plt.show()