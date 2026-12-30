# -*- coding: utf-8 -*-
"""
Created on Fri Mar 14 20:09:57 2025

@author: Venkatesh Krishnamoorthy
"""

# Import necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Step 1: Load the dataset
file_path = 'loan_borowwer_data.csv'
df = pd.read_csv(file_path)

# Step 2: Initial Data Analysis
print("\nBasic Information about Data:")
print(df.info())

print("\nMissing Values in Each Column:")
print(df.isnull().sum())

# Step 3: Handle Categorical Features
# Encode 'purpose' column using LabelEncoder
print("\nEncoding 'purpose' column:")
print(f"Unique values before encoding: {df['purpose'].unique()}")
le = LabelEncoder()
df['purpose'] = le.fit_transform(df['purpose'])
print(f"Unique values after encoding: {df['purpose'].unique()}")

# Step 4: Handle Missing Values
print("\nHandling Missing Values...")
imputer = SimpleImputer(strategy='most_frequent')
df_imputed = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)

print("\nMissing Values After Imputation:")
print(df_imputed.isnull().sum())

# Step 5: Split the data into train and test sets
X = df_imputed.drop('not.fully.paid', axis=1)
y = df_imputed['not.fully.paid']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 6: Fit a Random Forest Classifier
print("\nTraining Random Forest Classifier...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)

# Evaluate Random Forest Model
print("\nRandom Forest Classifier Results:")
print(f"Accuracy: {accuracy_score(y_test, y_pred_rf):.4f}")
print("Classification Report:")
print(classification_report(y_test, y_pred_rf))

# Step 7: Fit a Gradient Boosting Classifier (for better accuracy)
print("\nTraining Gradient Boosting Classifier...")
gb_model = GradientBoostingClassifier(n_estimators=100, random_state=42)
gb_model.fit(X_train, y_train)
y_pred_gb = gb_model.predict(X_test)

# Evaluate Gradient Boosting Model
print("\nGradient Boosting Classifier Results:")
print(f"Accuracy: {accuracy_score(y_test, y_pred_gb):.4f}")
print("Classification Report:")
print(classification_report(y_test, y_pred_gb))

# Step 8: Display Confusion Matrix for Both Models
print("\nConfusion Matrix for Random Forest:")
print(confusion_matrix(y_test, y_pred_rf))

print("\nConfusion Matrix for Gradient Boosting:")
print(confusion_matrix(y_test, y_pred_gb))
