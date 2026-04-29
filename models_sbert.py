from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Load fine-tuned MPNet
model = SentenceTransformer("sbert_mpnet_finetuned")

def sbert_features_full_batch(texts1, texts2, batch_size=32):
    """
    Compute full SBERT features:
    - Cosine similarity (scalar)
    - Absolute difference (embedding vector)
    - Element-wise multiplication (embedding vector)
    """
    emb1 = model.encode(texts1, batch_size=batch_size, show_progress_bar=True)
    emb2 = model.encode(texts2, batch_size=batch_size, show_progress_bar=True)

    features = []
    for v1, v2 in zip(emb1, emb2):
        cos = cosine_similarity([v1], [v2])[0][0]
        abs_diff = np.abs(v1 - v2)
        mult = v1 * v2
        feat = np.concatenate([[cos], abs_diff, mult])
        features.append(feat)
    return features