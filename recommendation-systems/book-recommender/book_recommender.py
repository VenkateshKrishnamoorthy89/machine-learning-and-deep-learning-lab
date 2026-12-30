# -*- coding: utf-8 -*-
"""
Created on Sun Mar 23 18:14:58 2025

@author: Venkatesh Krishnamoorthy
"""

# Import necessary libraries
import pandas as pd
from sklearn.neighbors import NearestNeighbors


# ================================
# 1. Load the Data
# ================================

# Load the first 10,000 rows from each file
ratings = pd.read_csv('BX-Book-Ratings.csv', delimiter=',', encoding='latin1', nrows=10000, on_bad_lines='skip', quotechar='"')
books = pd.read_csv('BX-Books.csv', delimiter=',', encoding='latin1', nrows=10000, on_bad_lines='skip', quotechar='"')
users = pd.read_csv('BX-Users.csv', delimiter=',', encoding='latin1', nrows=10000, on_bad_lines='skip', quotechar='"')

# ================================
# 2. Clean the Data
# ================================

# ---- Fix Ratings Data ----
# Clean up the column names if needed
ratings.columns = ratings.columns.str.strip()

# Convert data types
ratings['rating'] = pd.to_numeric(ratings['rating'], errors='coerce')
ratings['user_id'] = pd.to_numeric(ratings['user_id'], errors='coerce')

# Drop missing values if necessary
ratings = ratings.dropna()
ratings.columns = ['user_id', 'isbn', 'rating']
ratings['rating'] = pd.to_numeric(ratings['rating'], errors='coerce')
ratings['user_id'] = pd.to_numeric(ratings['user_id'], errors='coerce')

# ---- Fix Books Data ----
if books.shape[1] == 5:
    books.columns = ['isbn', 'book_title', 'book_author', 'year_of_publication', 'publisher']

# ---- Fix Users Data ----

# If the shape is less than expected, adjust accordingly
if users.shape[1] >= 4:
    users.iloc[:, 1] = users.iloc[:, 1].astype(str).fillna('')
    users.iloc[:, 2] = users.iloc[:, 2].astype(str).fillna('')
    users.iloc[:, 3] = users.iloc[:, 3].astype(str).fillna('')
    
    # Fix the users data by combining location fields
    users['location'] = users.iloc[:, 1] + ', ' + users.iloc[:, 2] + ', ' + users.iloc[:, 3]
    
    # Keep only the necessary columns and rename them
    users = users[[0, 'location', 4]]
    users.columns = ['user_id', 'location', 'age']
    
    # Convert age and user_id to numeric types (if applicable)
    users['age'] = pd.to_numeric(users['age'], errors='coerce')
    users['user_id'] = pd.to_numeric(users['user_id'], errors='coerce')
    
    # Clean up any quotes
    users['location'] = users['location'].str.replace('"', '')

    # Drop any rows with missing data
    users = users.dropna()

# ================================
# 3. Merge the Data
# ================================

# Merge ratings with books data
data = ratings.merge(books, on='isbn')

# Remove duplicates
data = data.drop_duplicates(subset=['user_id', 'book_title'])

# ================================
# 4. Build the Recommendation Engine
# ================================

# Create a pivot table for user-based collaborative filtering
pivot_table = data.pivot(index='user_id', columns='book_title', values='rating').fillna(0)

# Fit the nearest neighbors model
model = NearestNeighbors(metric='cosine', algorithm='brute')
model.fit(pivot_table)

# ================================
# 5. Define the Recommendation Function
# ================================

def recommend_books(user_id, n_recommendations=5):
    if user_id not in pivot_table.index:
        return "User not found"
    
    # Fix: Pass as DataFrame to retain feature names and avoid warnings
    distances, indices = model.kneighbors(pivot_table.loc[[user_id]], n_neighbors=n_recommendations + 1)
    
    recommendations = []
    for i in range(1, n_recommendations + 1):
        similar_user_id = pivot_table.index[indices[0][i]]
        recommended_books = data.loc[data['user_id'] == similar_user_id, 'book_title'].unique()
        recommendations.extend(recommended_books[:n_recommendations])
        
    return list(set(recommendations))

# ================================
# 6. Test the Recommendation Engine
# ================================

sample_user = pivot_table.index[0]
recommendations = recommend_books(sample_user)
print("Recommended books for user:")
print(recommendations)






