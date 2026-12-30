# -*- coding: utf-8 -*-
"""
Created on Tue Apr 15 21:27:55 2025

@author: Venkatesh Krishnamoorthy
"""

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Tokenize Function
def Tokenize(text):
    tokens = word_tokenize(text.lower())
    return [token for token in tokens if token.isalnum()]

# Remove Stop Words
def RemoveStopWords(tokens):
    stop_words = set(stopwords.words('english'))
    return [token for token in tokens if token not in stop_words]

# Lemmatize Function
def Lemmatize(tokens):
    lemmatizer = WordNetLemmatizer()
    return [lemmatizer.lemmatize(token) for token in tokens]

# Refine Function
def Refine(text):
    tokens = Tokenize(text)
    tokens = RemoveStopWords(tokens)
    tokens = Lemmatize(tokens)
    return tokens
