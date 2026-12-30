
from sklearn.feature_extraction.text import TfidfVectorizer
from Corpus import MakeCorpus

def PresenceAbsenceVectorization(sentences):
    corpus = MakeCorpus(sentences)
    vectors = []
    for sentence in sentences:
        words = set(sentence.strip().split())
        vector = [1 if word in words else 0 for word in corpus]
        vectors.append(vector)
    return vectors

def CountVectorization(sentences):
    corpus = MakeCorpus(sentences)
    vectors = []
    for sentence in sentences:
        words = sentence.strip().split()
        vector = [words.count(word) for word in corpus]
        vectors.append(vector)
    return vectors

def TFIDFVectorization(sentences):
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(sentences)
    return tfidf_matrix.toarray(), vectorizer.get_feature_names_out()
