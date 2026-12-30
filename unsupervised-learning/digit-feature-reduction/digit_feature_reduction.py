# -*- coding: utf-8 -*-
"""
Created on Mon Mar 17 15:12:50 2025

@author: Venkatesh Krishnamoorthy
"""

import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix
import numpy as np

# Q1: Load the dataset
digits = load_digits()
X = digits.data
y = digits.target

# Helper function to plot the image
def plot_digit_image(index, data, labels):
    image = data[index].reshape(8, 8)
    label = labels[index]
    plt.imshow(image, cmap='gray')
    plt.title(f"Label: {label}")
    plt.show()

plot_digit_image(0, X, y)

# Q2: Train-test split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Logistic Regression model without PCA
log_reg = LogisticRegression(max_iter=10000, solver='lbfgs', random_state=42)
log_reg.fit(X_train, y_train)

# Predictions and accuracy without PCA
y_pred = log_reg.predict(X_test)
accuracy_before_pca = accuracy_score(y_test, y_pred)
print(f"Accuracy without PCA: {accuracy_before_pca * 100:.2f}%")

# Q3: Perform PCA to explain 95% of the variance
pca = PCA(n_components=0.95, random_state=42)
X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)

# Number of components after PCA
print(f"Number of components after PCA: {pca.n_components_}")

# Q4: Fit a Logistic Regression model after PCA
log_reg_pca = LogisticRegression(max_iter=10000, solver='lbfgs', random_state=42)
log_reg_pca.fit(X_train_pca, y_train)

# Predictions and accuracy after PCA
y_pred_pca = log_reg_pca.predict(X_test_pca)
accuracy_after_pca = accuracy_score(y_test, y_pred_pca)
print(f"Accuracy after PCA: {accuracy_after_pca * 100:.2f}%")

# Compare the accuracy before and after PCA
print(f"Accuracy improvement after PCA: {accuracy_after_pca - accuracy_before_pca:.2f}%")

# Q5: Confusion matrix
conf_matrix = confusion_matrix(y_test, y_pred_pca)
print(f"Confusion Matrix:\n{conf_matrix}")

# Visualize wrong predictions
wrong_indices = np.where(y_pred_pca != y_test)[0]
print(f"Number of wrong predictions: {len(wrong_indices)}")

# Plot each wrong prediction with its predicted and actual label
for index in wrong_indices:
    plot_digit_image(index, X_test, y_test)
    print(f"Predicted: {y_pred_pca[index]}, Actual: {y_test[index]}")
