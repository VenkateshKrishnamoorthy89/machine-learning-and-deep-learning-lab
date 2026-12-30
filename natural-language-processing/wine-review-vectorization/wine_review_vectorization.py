# -*- coding: utf-8 -*-
"""
Created on Sat Apr 19 14:30:24 2025

@author: Venkatesh Krishnamoorthy
"""

import pandas as pd
from PreProcess import Refine
from Vectorization import CountVectorization, TFIDFVectorization

def process_wine_data(input_csv_path, output_summary_path, output_vectors_path):
    # Load the dataset
    df = pd.read_csv(input_csv_path)

    # Step 1: Refine the descriptions
    df["Refined-Description"] = df["description"].astype(str).apply(lambda x: " ".join(Refine(x)))

    # Step 2: Count Vectorization
    count_vectors = CountVectorization(df["Refined-Description"].tolist())
    df["CountVectorizer Length"] = [len(vec) for vec in count_vectors] 

    # Step 3: TF-IDF Vectorization
    tfidf_vectors, tfidf_features = TFIDFVectorization(df["Refined-Description"].tolist())
    df["TF-IDF Vectorizer Length"] = [len(vec) for vec in tfidf_vectors] 

    # Save the updated dataframe with summary columns
    df.to_csv(output_summary_path, index=False)

    # Save full vectors separately for detailed inspection
    vector_df = pd.DataFrame({
        "Refined-Description": df["Refined-Description"],
        "CountVectorizer": count_vectors,
        "TFIDFVectorizer": tfidf_vectors.tolist()
    })
    vector_df.to_csv(output_vectors_path, index=False)

# Example usage
if __name__ == "__main__":
    process_wine_data(
        input_csv_path="Wine.csv",
        output_summary_path="Wine_Processed_Summary.csv",
        output_vectors_path="Wine_Full_Vectors.csv"
    )
