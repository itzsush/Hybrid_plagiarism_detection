from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from gensim.models import Word2Vec
import numpy as np

# -------- GLOBAL MODELS --------
vectorizer = TfidfVectorizer(max_features=5000)
w2v = None

# -------- TRAIN TF-IDF --------
def train_tfidf(texts):
    global vectorizer
    vectorizer.fit(texts)

# -------- LEXICAL SIMILARITY --------
def lexical_similarity(t1, t2):
    v = vectorizer.transform([t1, t2])
    return cosine_similarity(v[0], v[1])[0][0]

# -------- TRAIN WORD2VEC --------
def train_word2vec(texts):
    global w2v
    tokenized = [t.split() for t in texts]
    w2v = Word2Vec(sentences=tokenized, vector_size=100, window=5, min_count=2, workers=4)

# -------- SENTENCE VECTOR --------
def sentence_vector(text):
    global w2v
    words = text.split()

    if w2v is None:
        return np.zeros(100)

    vectors = [w2v.wv[w] for w in words if w in w2v.wv]

    if len(vectors) == 0:
        return np.zeros(100)

    return np.mean(vectors, axis=0)

# -------- SEMANTIC SIMILARITY --------
def semantic_similarity(t1, t2):
    v1 = sentence_vector(t1)
    v2 = sentence_vector(t2)
    return cosine_similarity([v1], [v2])[0][0]

# -------- HYBRID SIMILARITY --------
def hybrid_similarity(t1, t2, alpha=0.6):
    L = lexical_similarity(t1, t2)
    S = semantic_similarity(t1, t2)
    return alpha * L + (1 - alpha) * S

def get_lexical(t1, t2):
    return lexical_similarity(t1, t2)

def get_semantic(t1, t2):
    return semantic_similarity(t1, t2)

def jaccard_similarity(t1, t2):
    s1 = set(t1.split())
    s2 = set(t2.split())
    return len(s1 & s2) / len(s1 | s2)