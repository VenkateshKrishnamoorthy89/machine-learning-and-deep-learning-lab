# -*- coding: utf-8 -*-
"""
Created on Tue Mar 18 17:44:49 2025

@author: Venkatesh Krishnamoorthy
"""

# Import necessary libraries
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Load and display the image
file_path = 'dogs.jpeg'
image = Image.open(file_path)
plt.imshow(image)
plt.axis('off')
plt.title("Original Image")
plt.show()

# Q1: Convert the image to a numpy array
img_array = np.array(image)
print(f"Image dimensions: {img_array.shape}")

# Q2: Reshape the image into a two-dimensional array (pixels, RGB)
pixels = img_array.reshape(-1, 3)
print(f"Two dimensional array: {pixels}")

# Q3: Apply KMeans clustering with k=3
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
kmeans.fit(pixels)

# Q4: Get the cluster labels for each pixel
segmented_img = kmeans.labels_.reshape(img_array.shape[:2])

# Plot the segmented image
plt.figure(figsize=(6, 6))
plt.imshow(segmented_img, cmap='viridis')
plt.axis('off')
plt.title("Segmented Image (3 Clusters)")
plt.show()

# Q5: Find the dominant colors
# Function to manually map RGB to common color names
def get_color_name(rgb):
    colors = {
        (0, 0, 0): 'Black', (255, 255, 255): 'White', (255, 0, 0): 'Red',
        (0, 255, 0): 'Lime', (0, 0, 255): 'Blue', (255, 255, 0): 'Yellow',
        (0, 255, 255): 'Cyan', (255, 0, 255): 'Magenta', (192, 192, 192): 'Silver',
        (128, 128, 128): 'Gray', (128, 0, 0): 'Maroon', (128, 128, 0): 'Olive',
        (0, 128, 0): 'Green', (128, 0, 128): 'Purple', (0, 128, 128): 'Teal',
        (0, 0, 128): 'Navy', (210, 180, 140): 'Tan', (255, 165, 0): 'Orange',
        (255, 215, 0): 'Gold', (240, 230, 140): 'Khaki', (255, 182, 193): 'Pink'
    }
    min_dist = float('inf')
    closest_color = None
    for color, name in colors.items():
        dist = sum((component1 - component2) ** 2 for component1, component2 in zip(rgb, color))
        if dist < min_dist:
            min_dist = dist
            closest_color = name
    return closest_color

# Get the dominant colors and their names
dominant_colors = kmeans.cluster_centers_.astype(int)
color_names = [get_color_name(color) for color in dominant_colors]

# Display the dominant colors visually with names
plt.figure(figsize=(8, 2))
plt.title("Dominant Colors")
plt.xticks([])
plt.yticks([])

for i, color in enumerate(dominant_colors):
    plt.fill_between([i, i + 1], 0, 1, color=color / 255)
    plt.text(i + 0.5, -0.5, color_names[i], ha='center', fontsize=10)

plt.xlim(0, 3)
plt.show()

# Print the RGB values and color names
for i, color in enumerate(dominant_colors):
    print(f"Color {i + 1}: RGB {color} -> {color_names[i]}")
