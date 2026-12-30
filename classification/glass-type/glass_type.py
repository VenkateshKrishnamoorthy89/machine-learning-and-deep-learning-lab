# -*- coding: utf-8 -*-
"""
Created on Wed Mar 19 14:40:41 2025

@author: Venkatesh Krishnamoorthy
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, KFold, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")

# Load the data
file_path = 'glass.csv'
data = pd.read_csv(file_path)

# Q1. Bar plot of different types of glasses
plt.figure(figsize=(8, 5))
sns.countplot(x='Type', data=data)
plt.title('Frequency of Different Glass Types')
plt.xlabel('Glass Type')
plt.ylabel('Count')
plt.show()

# Split the data into features and target variable
X = data.drop('Type', axis=1)
y = data['Type']

# Q2. Train-test split and decision tree classifier
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

dtc = DecisionTreeClassifier(random_state=42)
dtc.fit(X_train, y_train)

# Predictions and accuracy
y_pred = dtc.predict(X_test)
dtc_accuracy = accuracy_score(y_test, y_pred)
print(f'Decision Tree Accuracy: {dtc_accuracy:.2f}')

# Q3. K-fold cross-validation with 3 splits
kf = KFold(n_splits=3, shuffle=True, random_state=42)
kf_accuracies = []

for train_index, test_index in kf.split(X):
    X_train_k, X_test_k = X.iloc[train_index], X.iloc[test_index]
    y_train_k, y_test_k = y.iloc[train_index], y.iloc[test_index]
    
    dtc_k = DecisionTreeClassifier(random_state=42)
    dtc_k.fit(X_train_k, y_train_k)
    y_pred_k = dtc_k.predict(X_test_k)
    
    accuracy = accuracy_score(y_test_k, y_pred_k)
    kf_accuracies.append(accuracy)

print(f'K-Fold Accuracies: {kf_accuracies}')

# Q4. Grid search with 10-fold cross-validation for RandomForestClassifier
param_grid = {'n_estimators': [10, 50, 100, 150, 200]}
grid_search = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=10)
grid_search.fit(X_train, y_train)

# Best estimator from grid search
best_estimator = grid_search.best_estimator_
best_params = grid_search.best_params_
best_score = grid_search.best_score_

print(f'Best RandomForest Parameters: {best_params}')
print(f'Best RandomForest Cross-Validation Accuracy: {best_score:.2f}')
