from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from openai import OpenAI

client = OpenAI(api_key="YOUR_API_KEY")

# Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Load index
index = faiss.read_index("vector.index")

# Load chunks
with open("chunks.txt", "r", encoding="utf-8") as f:
    chunks = [line.strip() for line in f.readlines()]

query = input("Ask question: ")

# Query embedding
query_embedding = model.encode([query])
query_embedding = np.array(query_embedding).astype('float32')

# Retrieve
distances, indices = index.search(query_embedding, 2)

retrieved_context = "\n".join([chunks[idx] for idx in indices[0]])

prompt = f"""
Answer the question using ONLY the context below.


Context:
{retrieved_context}

Question:
{query}
"""

response = client.chat.completions.create(
    model="gpt-4.1-mini",
    messages=[
        {"role": "user", "content": prompt}
    ]
)

print("\nAnswer:\n")
print(response.choices[0].message.content)