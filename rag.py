import requests
import numpy as np
from pathlib import Path

# Model Allocation

OLLAMA = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "qwen3:4b-instruct"

def embed(texts):
    r = requests.post(f"{OLLAMA}/api/embed", json= {
        "model": EMBED_MODEL,
        "input": texts,
        "keep_alive": "10s"
    })
    return np.array(r.json()["embeddings"])

def ask_llm(prompt):
    r = requests.post(f"{OLLAMA}/api/chat", json= {
        "model": CHAT_MODEL, "Stream": False,
        "messages": [{"role": "user", "content": prompt}],
        "keep_alive": "10s"
    })
    return r.json()["message"]["content"]

# Chunking

chunks = []
for file in Path("docs").glob("*.md"):
    chunks += [p.strip() for p in file.read_text(encoding="utf-8").split("\n\n") if p.strip()]

# Vectorisation

chunk_vectors = embed(chunks)
print(f"Indexed {len(chunks)} chunks\n")

# Searching

def retrieve(question, k=3):
    q = embed([question])[0]
    scores = chunk_vectors @ q / (np.linalg.norm(chunk_vectors, axis=1) * np.linalg.norm(q))
    return [chunks[i] for i in np.argsort(scores)[::-1][:k]]

# Prompting

while True:
    question = input("Ask: ")
    context = "\n\n".join(retrieve(question))
    prompt = f"""Answer the question using ONLY the context below.
    If the answer isn't in the context, say "I dont Know".

context:
{context}

Question: {question}"""
    print("\n" + ask_llm(prompt) + "\n")