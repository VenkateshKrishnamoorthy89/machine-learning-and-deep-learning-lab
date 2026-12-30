# -*- coding: utf-8 -*-
"""
Created on Wed Mar 19 15:07:41 2025

@author: Venkatesh Krishnamoorthy
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
import matplotlib.pyplot as plt

# Q1.Load the data
file_path = 'letterCG.data'
data = pd.read_csv(file_path, delimiter=r'\s+', header=None)

# Set column names
data.columns = data.iloc[0]
data = data.drop(index=0).reset_index(drop=True)

# Split into features and target
X = data.drop('Class', axis=1).astype(float)
y = data['Class']
print(f"X variable after splitting:{X}")
print(f"y variable after splitting:{y}")

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize lists for storing accuracy values
n_learners = range(1, 17)
accuracy_depth_1 = []
accuracy_depth_2 = []

# Q2: AdaBoost with max_depth=1
for n in n_learners:
    model = AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1), n_estimators=n, random_state=42)
    model.fit(X_train, y_train)
    accuracy = model.score(X_test, y_test)
    accuracy_depth_1.append(accuracy)

# Q3: AdaBoost with max_depth=2
for n in n_learners:
    model = AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=2), n_estimators=n, random_state=42)
    model.fit(X_train, y_train)
    accuracy = model.score(X_test, y_test)
    accuracy_depth_2.append(accuracy)

# Plot the accuracy vs number of weak learners
plt.figure(figsize=(10, 6))
plt.plot(n_learners, accuracy_depth_1, label="max_depth=1", marker='o')
plt.plot(n_learners, accuracy_depth_2, label="max_depth=2", marker='o')
plt.title("Test Accuracy vs Number of Weak Learners")
plt.xlabel("Number of Weak Learners")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()
plt.show()
