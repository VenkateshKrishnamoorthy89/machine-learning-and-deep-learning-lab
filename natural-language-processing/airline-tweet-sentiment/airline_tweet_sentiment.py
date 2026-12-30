# -*- coding: utf-8 -*-
"""
Created on Sat Jun  7 22:15:46 2025

@author: Venkatesh Krishnamoorthy
"""

import pandas as pd
import re
import string
from collections import Counter
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Task1 : Load data and select only required columns
train_df = pd.read_csv('Tweets-train.csv')
test_df = pd.read_csv('Tweets-test.csv')
train_df = train_df[['airline_sentiment', 'text']]
test_df = test_df[['airline_sentiment', 'text']]

# Tasks 2-3: Cleaning function
def clean_tweet(text):
    text = text.lower()
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'[' + string.punctuation + ']', '', text)
    text = re.sub(r'[:;=8xX][-^]?[)(DPpOo3]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Custom stopwords (manual)
basic_stopwords = {
    'i','me','my','myself','we','our','ours','ourselves','you','your','yours','yourself',
    'yourselves','he','him','his','himself','she','her','hers','herself','it','its','itself',
    'they','them','their','theirs','themselves','what','which','who','whom','this','that',
    'these','those','am','is','are','was','were','be','been','being','have','has','had',
    'having','do','does','did','doing','a','an','the','and','but','if','or','because','as',
    'until','while','of','at','by','for','with','about','against','between','into','through',
    'during','before','after','above','below','to','from','up','down','in','out','on','off',
    'over','under','again','further','then','once','here','there','when','where','why','how',
    'all','any','both','each','few','more','most','other','some','such','no','nor','not',
    'only','own','same','so','than','too','very','s','t','can','will','just','don','should','now'
}

# Custom airline keywords
custom_words = set([
    'americanair', 'united', 'delta', 'southwestair',
    'jetblue', 'virginamerica', 'usairways', 'flight', 'plane'
])

# Task4: Helper to list common words
def common_words(df, column, sentiment):
    words = df[df['airline_sentiment'] == sentiment][column].str.split().sum()
    return Counter(words).most_common(15)

# Clean tweets
train_df['clean_text'] = train_df['text'].apply(clean_tweet)

#Task 5: Remove stopwords
train_df['no_stopwords'] = train_df['clean_text'].apply(
    lambda x: ' '.join([word for word in x.split() if word not in basic_stopwords])
)

# Task 6: Remove airline-specific words
train_df['final_clean'] = train_df['no_stopwords'].apply(
    lambda x: ' '.join([word for word in x.split() if word not in custom_words])
)

# Save the cleaned training data
train_df.to_csv('Tweets-train-cleaned.csv', index=False)


# Print common words per sentiment and observations
for column_name, label in [('clean_text', 'Before Stopwords'), 
                           ('no_stopwords', 'After Stopwords'), 
                           ('final_clean', 'After Removing Airline Words')]:
    print(f"\nTop 15 words per sentiment ({label}):\n")
    for sentiment in train_df['airline_sentiment'].unique():
        top_words = common_words(train_df, column_name, sentiment)
        print(f"{sentiment.capitalize()} Sentiment: {top_words}")
        
        # Add sentiment-specific observations after final cleaning
        if column_name == 'final_clean':
            if sentiment == 'positive':
                print("Observation: Positive tweets focus on appreciation and praise — e.g., 'thanks', 'great', 'awesome'.\n")
            elif sentiment == 'neutral':
                print("Observation: Neutral tweets often contain informational or procedural terms — e.g., 'please', 'dm', 'flights'.\n")
            elif sentiment == 'negative':
                print("Observation: Negative tweets emphasize problems — e.g., 'cancelled', 'help', 'delayed', 'hold'.\n")

# Tasks 7-8: Encode and vectorize
le = LabelEncoder()
train_df['sentiment_encoded'] = le.fit_transform(train_df['airline_sentiment'])
vectorizer = TfidfVectorizer()
X_train = vectorizer.fit_transform(train_df['final_clean'])
y_train = train_df['sentiment_encoded']

# Task 9: Train model
clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, y_train)

# Task 10: Prepare test data
test_df['clean_text'] = test_df['text'].apply(clean_tweet)
test_df['no_stopwords'] = test_df['clean_text'].apply(
    lambda x: ' '.join([word for word in x.split() if word not in basic_stopwords])
)
test_df['final_clean'] = test_df['no_stopwords'].apply(
    lambda x: ' '.join([word for word in x.split() if word not in custom_words])
)
test_df.to_csv('Tweets-test-cleaned.csv', index=False)

# Encode test sentiment and vectorize
y_test = le.transform(test_df['airline_sentiment'])
X_test = vectorizer.transform(test_df['final_clean'])


# Task11: Predict and evaluate
y_pred = clf.predict(X_test)
conf_mat = confusion_matrix(y_test, y_pred)
acc = accuracy_score(y_test, y_pred)

# Task12: Display confusion matrix
disp = ConfusionMatrixDisplay(confusion_matrix=conf_mat, display_labels=le.classes_)
disp.plot(cmap='Blues')
plt.title("Confusion Matrix")
plt.show()

#Task13: Compute Model Accuracy
print(f"\nModel Accuracy: {acc * 100:.2f}%")
