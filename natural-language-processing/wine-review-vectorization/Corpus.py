
def MakeCorpus(sentences):
    corpus = set()
    for sentence in sentences:
        words = sentence.strip().split()
        corpus.update(words)
    return list(corpus)
