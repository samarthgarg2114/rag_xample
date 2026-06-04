from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
print("INGEST STARTED") 
# Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Read file
with open('data/sample.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# Simple chunking
chunks = text.split('\n')

# Remove empty chunks
chunks = [c.strip() for c in chunks if c.strip()]

print("Chunks:")
for c in chunks:
    print(c)

# Generate embeddings
embeddings = model.encode(chunks)

# Convert to numpy
embeddings = np.array(embeddings).astype('float32')

# Create FAISS index
dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

# Add embeddings
index.add(embeddings)

# Save index
faiss.write_index(index, "vector.index")

# Save chunks
with open("chunks.txt", "w", encoding="utf-8") as f:
    for chunk in chunks:
        f.write(chunk + "\n")

print("Index created successfully")
print("DONE")