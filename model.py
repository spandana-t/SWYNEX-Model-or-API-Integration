"""
model.py
Loads the pretrained Sentence Transformer model (all-MiniLM-L6-v2)
and converts complaint text into numerical embeddings.
"""

from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"


def load_embedding_model() -> SentenceTransformer:
    """Load and return the pretrained Sentence Transformer model."""
    return SentenceTransformer(MODEL_NAME)


def generate_embeddings(model: SentenceTransformer, texts: list[str]):
    """
    Convert a list of complaint descriptions into dense vector embeddings.
    Returns a 2D numpy array of shape (len(texts), embedding_dim).
    """
    if not texts:
        return []
    return model.encode(texts, convert_to_numpy=True)
