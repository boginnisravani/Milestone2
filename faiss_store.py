import os
import re
import pickle
import unicodedata
import faiss
from sentence_transformers import SentenceTransformer

CHUNKS_FOLDER = "../Milestone1/txt_output"
FAISS_FOLDER = "faiss_store"

os.makedirs(FAISS_FOLDER, exist_ok=True)

def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n\n", text)
    text = re.sub(r"[^\x09\x0A\x0D\x20-\x7E]", "", text)
    return text.strip()

model = SentenceTransformer("all-MiniLM-L6-v2")

all_chunks = []

for file in os.listdir(CHUNKS_FOLDER):
    if file.endswith("_chunks.txt"):
        with open(os.path.join(CHUNKS_FOLDER, file), "r", encoding="utf-8") as f:
            content = f.read()

        raw_chunks = re.split(r"--- Chunk \d+ ---", content)

        for chunk in raw_chunks:
            chunk = clean_text(chunk)
            if len(chunk) > 80:
                all_chunks.append(chunk)

print(f"Total cleaned chunks loaded: {len(all_chunks)}")

embeddings = model.encode(
    all_chunks,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

dimension = embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)
index.add(embeddings)

faiss.write_index(index, os.path.join(FAISS_FOLDER, "index.faiss"))

with open(os.path.join(FAISS_FOLDER, "chunks.pkl"), "wb") as f:
    pickle.dump(all_chunks, f)

print("FAISS index created successfully")

def search_query(query, top_k=3):
    query = clean_text(query)
    query_embedding = model.encode(
        [query],
        normalize_embeddings=True
    )

    scores, indices = index.search(query_embedding, top_k)

    for score, idx in zip(scores[0], indices[0]):
        print(all_chunks[idx])
        print("-" * 80)

search_query("What is the Indian Penal Code?")