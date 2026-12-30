# -*- coding: utf-8 -*-
"""
Created on Mon Mar 17 23:20:13 2025

@author: Venkatesh Krishnamoorthy
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report

# Load the data
file_path = 'run_or_walk.csv'
data = pd.read_csv(file_path)

# Q1: List out the columns in the dataset
columns = data.columns.tolist()
print('Columns in dataset:', columns)

# Q2: Set target variable and predictors
X = data.iloc[:, 5:]
y = data['activity']
print('Target variable:', y.name)
print('Predictor variables:', X.columns.tolist())

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Q3: Full dataset model
gnb = GaussianNB()
gnb.fit(X_train, y_train)
y_pred = gnb.predict(X_test)
print('Full Model Accuracy:', accuracy_score(y_test, y_pred))
print('Classification Report:\n', classification_report(y_test, y_pred))

# Q4: Acceleration-only model
X_accel = data[['acceleration_x', 'acceleration_y', 'acceleration_z']]
X_train_accel, X_test_accel, y_train, y_test = train_test_split(X_accel, y, test_size=0.2, random_state=42)
gnb_accel = GaussianNB()
gnb_accel.fit(X_train_accel, y_train)
y_pred_accel = gnb_accel.predict(X_test_accel)
print('Acceleration Model Accuracy:', accuracy_score(y_test, y_pred_accel))
print('Classification Report (Acceleration):\n', classification_report(y_test, y_pred_accel))

# Gyro-only model
X_gyro = data[['gyro_x', 'gyro_y', 'gyro_z']]
X_train_gyro, X_test_gyro, y_train, y_test = train_test_split(X_gyro, y, test_size=0.2, random_state=42)
gnb_gyro = GaussianNB()
gnb_gyro.fit(X_train_gyro, y_train)
y_pred_gyro = gnb_gyro.predict(X_test_gyro)
print('Gyro Model Accuracy:', accuracy_score(y_test, y_pred_gyro))
print('Classification Report (Gyro):\n', classification_report(y_test, y_pred_gyro))

# Comment on accuracy difference
print("\nComment on Accuracy:")
print("- The model using acceleration values alone achieved a higher accuracy (~95.89%) compared to the model using gyro values (~65.35%).")
print("- This indicates that acceleration data is more informative for distinguishing between running and walking compared to gyro data.")
