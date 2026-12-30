# -*- coding: utf-8 -*-
"""
Created on Mon May 19 00:23:27 2025

@author: Venkatesh Krishnamoorthy
"""

# Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Load the dataset
df = pd.read_csv("cars.csv")

# Clean column names
df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_').str.replace('(', '').str.replace(')', '')

# ------------------------ Exploratory Data Analysis ------------------------

# Univariate Analysis: Plot distributions of numerical features
numerical_cols = ['price', 'distance_travelledkms', 'car_age', 'brand_rank']
for col in numerical_cols:
    plt.figure()
    sns.histplot(df[col], kde=True)
    plt.title(f'Distribution of {col}')
    plt.xlabel(col)
    plt.ylabel('Frequency')
    plt.tight_layout()

# Multivariate analysis to determine correlations.
# Correlation Heatmap
plt.figure(figsize=(10, 6))
sns.heatmap(df[numerical_cols].corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap of Numerical Features')
plt.tight_layout()
plt.show()

# ------------------------ Data Preparation ------------------------

# Encode categorical variables
categorical_cols = ['brand', 'fuel_type', 'city', 'model_name']
df_encoded = df.copy()
label_encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    df_encoded[col] = le.fit_transform(df_encoded[col])
    label_encoders[col] = le

# Define feature columns and target variable
features = ['year', 'brand', 'model_name', 'distance_travelledkms',
            'fuel_type', 'city', 'brand_rank', 'car_age']
X = df_encoded[features]
y = df_encoded['price']

# Split into training and testing datasets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Laying out regression experiment space.
# ------------------------ Model Training ------------------------

models = {
    'LinearRegression': LinearRegression(),
    'DecisionTreeRegressor': DecisionTreeRegressor(random_state=42),
    'RandomForestRegressor': RandomForestRegressor(random_state=42)
}

results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    mse = mean_squared_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    results[name] = {'MSE': mse, 'R2': r2}


print("results:",results)

# Print model performance
print("\nModel Performance Comparison:")
performance_df = pd.DataFrame(results).T
print(performance_df)

# ------------------------ Feature Importance ------------------------

# Feature importance from Random Forest
rf_model = models['RandomForestRegressor']
feature_importance = rf_model.feature_importances_
important_features = pd.Series(feature_importance, index=features).sort_values(ascending=False)

print("\nMost Important Features (from Random Forest):")
print(important_features)

# ------------------------ Linear Regression Coefficients ------------------------

# Extract and display coefficients from Linear Regression
lr_model = models['LinearRegression']
lr_coefficients = pd.Series(lr_model.coef_, index=features).sort_values(ascending=False)

print("\nFeature Coefficients from Linear Regression:")
print(lr_coefficients)

# Plot Feature Importances
plt.figure(figsize=(10, 6))
sns.barplot(x=important_features.values, y=important_features.index)
plt.title("Feature Importance from Random Forest")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()

# Plot Linear Regression Coefficients
plt.figure(figsize=(10, 6))
sns.barplot(x=lr_coefficients.values, y=lr_coefficients.index)
plt.title("Feature Coefficients from Linear Regression")
plt.xlabel("Coefficient Value")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()
