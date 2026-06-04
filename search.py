from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# Load model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Load FAISS index
index = faiss.read_index("vector.index")

# Load chunks
with open("chunks.txt", "r", encoding="utf-8") as f:
    chunks = [line.strip() for line in f.readlines()]

# User query
query = input("Ask question: ")

# Convert query to embedding
query_embedding = model.encode([query])

query_embedding = np.array(query_embedding).astype('float32')

# Search top 2
distances, indices = index.search(query_embedding, 2)

print("\nRelevant Results:\n")

for idx in indices[0]:
    print(chunks[idx])