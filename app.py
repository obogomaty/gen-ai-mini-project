from rag_index import build_index, retrieve

# Example documents
docs = [
    {"id": 1, "text": "The Eiffel Tower is in Paris."},
    {"id": 2, "text": "Python is a programming language."},
    {"id": 3, "text": "OpenAI creates advanced AI models."},
]

# Build the local index
build_index(docs)

# Example query
query = "Where is the Eiffel Tower located?"
results = retrieve(query)

print("Query:", query)
print("Top results from RAG (local embeddings):")
for r in results:
    print("-", r)
