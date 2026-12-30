# -*- coding: utf-8 -*-
"""
Created on Mon Mar 17 23:47:19 2025

@author: Venkatesh Krishnamoorthy
"""

import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC, LinearSVC
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report

# Q1: Load the data
file_path = 'College.csv'
data = pd.read_csv(file_path)

# Q2: Encode the target variable
encoder = LabelEncoder()
data['Private'] = encoder.fit_transform(data['Private'])

# Split data into features and target
X = data.drop('Private', axis=1)
y = data['Private']

# Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Q3: Fit a Linear SVM model
linear_svc = LinearSVC(max_iter=10000, random_state=42)
linear_svc.fit(X_train, y_train)
y_pred = linear_svc.predict(X_test)
print('Linear SVM Accuracy:', accuracy_score(y_test, y_pred))
print('Classification Report:\n', classification_report(y_test, y_pred))

# Q4: Preprocess using StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Fit Linear SVM model on scaled data
linear_svc_scaled = LinearSVC(max_iter=10000, random_state=42)
linear_svc_scaled.fit(X_train_scaled, y_train)
y_pred_scaled = linear_svc_scaled.predict(X_test_scaled)
print('Scaled Linear SVM Accuracy:', accuracy_score(y_test, y_pred_scaled))
print('Classification Report (Scaled):\n', classification_report(y_test, y_pred_scaled))

# Q5: Hyperparameter tuning using Grid Search for non-linear SVM
param_grid = {'C': [0.1, 1, 10, 100], 'kernel': ['rbf', 'poly', 'sigmoid']}
grid_search = GridSearchCV(SVC(), param_grid, cv=5)
grid_search.fit(X_train_scaled, y_train)

# Best model and score
best_params = grid_search.best_params_
best_score = grid_search.best_score_
print('Best Score from Grid Search:', best_score)
print('Best Parameters:', best_params)
