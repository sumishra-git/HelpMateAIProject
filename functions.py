"""
Utility functions: PDF processing, embeddings, ChromaDB, caching, reranking
"""

import re, pdfplumber, sqlite3, json, hashlib
from functools import lru_cache
from openai import OpenAI
import chromadb
from sentence_transformers import CrossEncoder

import os
os.environ["CHROMA_TELEMETRY_DISABLED"] = "1"

# ---------------- CONFIG ----------------
CHROMA_DIR = "chroma_store"
COLLECTION_NAME = "policy_chunks"
EMBED_MODEL = "text-embedding-ada-002"
CHAT_MODEL = "gpt-3.5-turbo"
RANKING_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CHUNK_SIZE, CHUNK_OVERLAP = 500, 100

# ---------------- OPENAI CLIENT ----------------
def get_client():
    if os.path.exists("OPENAI_API_Key.txt"):
        key = open("OPENAI_API_Key.txt").read().strip()
        return OpenAI(api_key=key)
    else:
        raise ValueError("No OpenAI API key found")
client = get_client()

# ---------------- PDF PROCESSING ----------------
def clean_text(text): return re.sub(r"\s+", " ", text).strip()

def load_pdf(pdf_path):
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = clean_text(page.extract_text() or "")
            pages.append((i+1, text))
    return pages

# ---------------- CHUNKING ----------------
def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    words = text.split(); chunks = []; start = 0
    while start < len(words):
        end = min(len(words), start + size)
        chunks.append(" ".join(words[start:end]))
        start += size - overlap
    return chunks

# ---------------- EMBEDDINGS ----------------
@lru_cache(maxsize=2048)
def embed(text):
    return client.embeddings.create(model=EMBED_MODEL, input=text).data[0].embedding

def embed_batch(texts):
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [r.embedding for r in resp.data]

# ---------------- CHROMADB ----------------
def get_collection():
    os.makedirs(CHROMA_DIR, exist_ok=True)
    return chromadb.PersistentClient(path=CHROMA_DIR).get_or_create_collection(COLLECTION_NAME)

def build_vector_db(pdf_path):
    pages = load_pdf(pdf_path)
    all_chunks, ids, metas = [], [], []
    for pnum, text in pages:
        for i, chunk in enumerate(chunk_text(text)):
            all_chunks.append(chunk)
            ids.append(f"p{pnum}_c{i}")
            metas.append({"page": pnum})
    vectors = embed_batch(all_chunks)
    col = get_collection()
    col.add(ids=ids, documents=all_chunks, metadatas=metas, embeddings=vectors)
    print(f" Indexed {len(all_chunks)} chunks into ChromaDB")

# ---------------- CACHE ----------------
class SQLiteCache:
    def __init__(self, db_path="cache.sqlite"):
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.execute("CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, v TEXT)")
        self.conn.commit()

    def _hash(self, query): return hashlib.sha256(query.encode()).hexdigest()

    def get(self, query):
        k = self._hash(query)
        row = self.conn.execute("SELECT v FROM cache WHERE k=?", (k,)).fetchone()
        return json.loads(row[0]) if row else None

    def set(self, query, value):
        k = self._hash(query)
        self.conn.execute("REPLACE INTO cache (k,v) VALUES (?,?)", (k, json.dumps(value)))
        self.conn.commit()

class Reranker:
    def __init__(self, model_name=RANKING_MODEL):
        self.model = CrossEncoder(model_name)

    def rerank(self, query, docs, top_k=3):
        pairs = [(query, d) for d in docs]
        scores = self.model.predict(pairs)
        ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in ranked[:top_k]]