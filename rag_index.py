
import os
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

# Local model switch
GENERATOR = os.getenv("GENERATOR")

if GENERATOR != "local":
    raise ValueError(
        "GENERATOR is not set to 'local'. To use local embeddings, set GENERATOR=local in your .env file."
    )

# Storage for documents and embeddings
DOCS = []
VECTORIZER = None
EMBEDDINGS = None

def build_index(docs):
    """
    Build a TF-IDF index for local RAG retrieval.
    Each doc should be a dict with 'id' and 'text'.
    """
    global DOCS, VECTORIZER, EMBEDDINGS
    DOCS = docs
    corpus = [doc["text"] for doc in docs]
    VECTORIZER = TfidfVectorizer()
    EMBEDDINGS = VECTORIZER.fit_transform(corpus)
    print(f"Indexed {len(DOCS)} documents locally.")

def retrieve(query, top_k=3):
    """
    Retrieve top_k documents based on cosine similarity to the query.
    """
    if not DOCS or EMBEDDINGS is None or VECTORIZER is None:
        raise ValueError("Index is empty. Call build_index(docs) first.")

    query_vec = VECTORIZER.transform([query])
    similarities = cosine_similarity(query_vec, EMBEDDINGS).flatten()
    top_indices = similarities.argsort()[-top_k:][::-1]

    results = [DOCS[i]["text"] for i in top_indices]
    return results
